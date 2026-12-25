"""خدمة FastAPI لجزء الـ AI (v3): تفريغ + RAG + Notes/Quiz.

العقد زي ما هو متفق عليه في README القسمين 4 و 7:
  POST /transcribe                          -> 202 {job_id, lecture_id, status}
  GET  /jobs/{job_id}                       -> queued/processing/done/failed
  POST /lectures/{lecture_id}/index         -> 202 job
  GET  /lectures/{lecture_id}/search?q=&k=  -> رد مباشر
  POST /lectures/{lecture_id}/notes         -> 202 job
  POST /lectures/{lecture_id}/quiz          -> 202 job
  GET  /health

قرارات موثقة (العقد ساكت عنها):
- شغلانة تفريغ تقيلة واحدة بس في نفس الوقت، والباقي بيستنى في طابور.
  شغلانات الـ RAG (فهرسة/توليد) ليها طابور منفصل عشان متستناش التفريغ.
- حالة الشغلانات بتتحفظ في SQLite على الديسك، فلو الخدمة وقعت وقامت
  الشغلانات اللي كانت queued/processing بتتكمل (التفريغ بيستأنف بـ --resume).
- الكويز بيرجع للباك إند بـ correct_index زي عقد القسم 6، والباك إند
  مسؤول إنه ميبعتهاش لمتصفح الطالب. لو عايز نسخة طالب جاهزة ابعت
  {"student_view": true} وهترجع من غير correct_index والشرح.
- الخدمة داخلية: الباك إند بس اللي يكلمها، ومتتعرضش للإنترنت مباشرة.

التشغيل من جذر المشروع:
  pip install -r service/requirements.txt
  GEMINI_API_KEY=... uvicorn service.app:app --host 127.0.0.1 --port 8000
"""
import json
import os
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = ROOT / "RAG" / "rag"
DATA_DIR = Path(os.getenv("SERVICE_DATA_DIR", ROOT / "service_data"))
UPLOAD_DIR = DATA_DIR / "uploads"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
ALLOWED_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm",
               ".mp3", ".m4a", ".wav", ".ogg", ".flac"}
LECTURE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# الـ RAG بيقرأ DB_DIR من البيئة وقت الاستيراد، فبنظبطه قبل ما نستورده
os.environ.setdefault("DB_DIR", str(DATA_DIR / "chroma_db"))
sys.path.insert(0, str(RAG_DIR))

import correct as correct_module      # noqa: E402
import generate                       # noqa: E402
import store                          # noqa: E402
from chunking import make_chunks      # noqa: E402

app = FastAPI(title="Lecture AI Service", version="3.0")

# ---------------------------------------------------------------- jobs store
_db_lock = threading.Lock()
_store_lock = threading.Lock()  # Chroma/embedding: عملية واحدة في نفس الوقت


def _db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DATA_DIR / "jobs.db")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS jobs (
               job_id TEXT PRIMARY KEY, lecture_id TEXT, kind TEXT,
               status TEXT, progress INTEGER, result TEXT, error TEXT,
               payload TEXT, created_at REAL, updated_at REAL)""")
    return conn


def _create_job(kind, lecture_id, payload):
    job_id = "job_" + uuid.uuid4().hex[:12]
    now = time.time()
    with _db_lock, _db() as conn:
        conn.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,0,NULL,NULL,?,?,?)",
            (job_id, lecture_id, kind, "queued",
             json.dumps(payload, ensure_ascii=False), now, now))
    return job_id


def _update_job(job_id, **fields):
    fields["updated_at"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    with _db_lock, _db() as conn:
        conn.execute(f"UPDATE jobs SET {cols} WHERE job_id=?",
                     (*fields.values(), job_id))


def _get_job(job_id):
    with _db_lock, _db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id=?",
                           (job_id,)).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------- workers
_transcribe_queue: queue.Queue = queue.Queue()
_rag_queue: queue.Queue = queue.Queue()


def _run_transcription(job):
    payload = json.loads(job["payload"])
    lecture_id = job["lecture_id"]
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    out_stem = TRANSCRIPT_DIR / lecture_id
    cmd = [os.getenv("TRANSCRIBE_PYTHON", sys.executable),
           str(ROOT / "Transcript" / "transcribe.py"), payload["file_path"],
           "--lecture-id", lecture_id,
           "--lang", payload.get("language") or "auto",
           "--out", str(out_stem), "--resume"]
    if payload.get("subject"):
        cmd += ["--subject", payload["subject"]]
    if os.getenv("WHISPER_MODEL"):
        cmd += ["--model", os.environ["WHISPER_MODEL"]]
    if os.getenv("FORCE_CPU") == "1":
        cmd.append("--cpu")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    tail = []
    for line in proc.stdout:
        tail.append(line.rstrip())
        m = re.match(r"\[\s*(\d+)%\]", line)
        if m:
            _update_job(job["job_id"], progress=int(m.group(1)))
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("التفريغ فشل: " + " | ".join(tail[-3:]))

    result = json.loads(
        (TRANSCRIPT_DIR / f"{lecture_id}_transcript.json")
        .read_text(encoding="utf-8"))
    if payload.get("correct_terms"):
        # مرحلة اختيارية: الأصل في result زي ما هو، والمصحح جنبه
        corrected = correct_module.correct_transcript(result)
        (TRANSCRIPT_DIR / f"{lecture_id}_transcript_corrected.json").write_text(
            json.dumps(corrected, ensure_ascii=False, indent=2),
            encoding="utf-8")
        result = {**result, "corrected_transcript": corrected}
    return result


def _run_rag_job(job):
    payload = json.loads(job["payload"])
    lecture_id = job["lecture_id"]
    # القفل على عمليات التخزين بس، مش على توليد الـ LLM،
    # عشان البحث ميتعطلش طول ما المذكرة بتتولد
    if job["kind"] == "index":
        chunks = make_chunks(payload["transcript"]["segments"])
        with _store_lock:
            store.save_chunks(lecture_id, chunks)
        return {"lecture_id": lecture_id, "chunks_count": len(chunks)}
    if job["kind"] == "notes":
        with _store_lock:
            chunks = store.all_chunks(lecture_id)
        notes = generate.make_notes(chunks)
        return {"lecture_id": lecture_id, "notes_markdown": notes}
    if job["kind"] == "quiz":
        with _store_lock:
            chunks = (store.search(lecture_id, payload["topic"], k=6)
                      if payload.get("topic")
                      else store.all_chunks(lecture_id))
        quiz = generate.make_quiz(lecture_id, chunks,
                                  payload.get("count") or 5)
        if payload.get("student_view"):
            for q in quiz["questions"]:
                q.pop("correct_index", None)
                q.pop("explanation", None)
        return quiz
    raise RuntimeError(f"نوع شغلانة مش معروف: {job['kind']}")


def _worker(job_queue, runner):
    while True:
        job_id = job_queue.get()
        try:
            job = _get_job(job_id)
            if not job or job["status"] in ("done", "failed"):
                continue
            _update_job(job_id, status="processing", progress=0, error=None)
            result = runner(job)
            _update_job(job_id, status="done", progress=100,
                        result=json.dumps(result, ensure_ascii=False))
        except Exception as e:  # الشغلانة تقع، الخدمة لا
            _update_job(job_id, status="failed", progress=0, error=str(e))
        finally:
            job_queue.task_done()


@app.on_event("startup")
def _startup():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_worker, args=(_transcribe_queue,
                     _run_transcription), daemon=True).start()
    threading.Thread(target=_worker, args=(_rag_queue, _run_rag_job),
                     daemon=True).start()
    # استرجاع الشغلانات اللي مكملتش قبل ما الخدمة تقف
    with _db_lock, _db() as conn:
        rows = conn.execute(
            "SELECT job_id, kind FROM jobs WHERE status IN "
            "('queued','processing') ORDER BY created_at").fetchall()
    for row in rows:
        _update_job(row["job_id"], status="queued", progress=0)
        (_transcribe_queue if row["kind"] == "transcribe"
         else _rag_queue).put(row["job_id"])


def _check_lecture_id(lecture_id):
    if not LECTURE_ID_RE.match(lecture_id or ""):
        raise HTTPException(422, "lecture_id لازم حروف/أرقام/-/_ بس، لحد 64 حرف")


def _accepted(job_id, lecture_id):
    return JSONResponse(status_code=202, content={
        "job_id": job_id, "lecture_id": lecture_id, "status": "queued"})


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok",
            "transcription_queue": _transcribe_queue.qsize(),
            "rag_queue": _rag_queue.qsize()}


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...),
                     lecture_id: str = Form(...),
                     language: str = Form("auto"),
                     subject: str = Form(""),
                     correct_terms: bool = Form(False)):
    _check_lecture_id(lecture_id)
    if language not in ("ar", "en", "auto"):
        raise HTTPException(422, "language لازم ar أو en أو auto")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(422, f"نوع ملف مش مسموح: {ext or 'من غير امتداد'}")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / f"{lecture_id}_{uuid.uuid4().hex[:8]}{ext}"
    size = 0
    with open(dest, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"الملف أكبر من {MAX_UPLOAD_MB}MB")
            f.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "الملف فاضي")
    job_id = _create_job("transcribe", lecture_id, {
        "file_path": str(dest), "language": language,
        "subject": subject, "correct_terms": correct_terms})
    _transcribe_queue.put(job_id)
    return _accepted(job_id, lecture_id)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(404, "الشغلانة مش موجودة")
    return {"job_id": job["job_id"], "lecture_id": job["lecture_id"],
            "status": job["status"], "progress": job["progress"],
            "result": json.loads(job["result"]) if job["result"] else None,
            "error": job["error"]}


class IndexBody(BaseModel):
    segments: list[dict]
    lecture_id: str | None = None
    source: str | None = None
    language: str | None = None
    duration: float | None = None


@app.post("/lectures/{lecture_id}/index")
def index_lecture(lecture_id: str, body: IndexBody):
    _check_lecture_id(lecture_id)
    if not body.segments:
        raise HTTPException(422, "الترانسكربت مفيهوش segments")
    job_id = _create_job("index", lecture_id,
                         {"transcript": body.model_dump()})
    _rag_queue.put(job_id)
    return _accepted(job_id, lecture_id)


@app.get("/lectures/{lecture_id}/search")
def search_lecture(lecture_id: str, q: str, k: int = 4):
    _check_lecture_id(lecture_id)
    if not q.strip():
        raise HTTPException(422, "q فاضية")
    try:
        with _store_lock:
            results = store.search(lecture_id, q, k=max(1, min(k, 20)))
    except LookupError as e:
        raise HTTPException(404, str(e))
    return {"lecture_id": lecture_id, "results": results}


class QuizBody(BaseModel):
    count: int = Field(default=5, ge=1, le=20)
    topic: str | None = None
    student_view: bool = False


@app.post("/lectures/{lecture_id}/notes")
def lecture_notes(lecture_id: str):
    _check_lecture_id(lecture_id)
    job_id = _create_job("notes", lecture_id, {})
    _rag_queue.put(job_id)
    return _accepted(job_id, lecture_id)


@app.post("/lectures/{lecture_id}/quiz")
def lecture_quiz(lecture_id: str, body: QuizBody | None = None):
    _check_lecture_id(lecture_id)
    body = body or QuizBody()
    job_id = _create_job("quiz", lecture_id, body.model_dump())
    _rag_queue.put(job_id)
    return _accepted(job_id, lecture_id)
