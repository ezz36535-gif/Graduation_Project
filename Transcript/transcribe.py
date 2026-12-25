"""
تحويل أي محاضرة (فيديو أو صوت) لنص بدقة عالية باستخدام Faster-Whisper.

أمثلة:
  python transcribe.py lecture.mp4
  python transcribe.py lecture.mp4 --glossary terms.txt
  python transcribe.py lecture.mp4 --glossary terms.txt --corrections fixes.txt --model large-v3
  python transcribe.py lecture.mp4 --lang auto
  python transcribe.py lecture.mp4 --lang en

ملف المصطلحات (terms.txt): مصطلح في كل سطر، مثلاً
  Pneumothorax
  Pleural Effusion

ملف التصحيحات (fixes.txt): الغلط=الصح في كل سطر، مثلاً
  نيمو سوراكس=Pneumothorax
  بلورا الإفيووجن=Pleural Effusion
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio


# ---------------------------------------------------------------- helpers
def pick_device_and_compute():
    """بيختار الكارت لو موجود ونوع الحساب اللي الكارت بيدعمه فعلاً، وإلا المعالج."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            supported = ctranslate2.get_supported_compute_types("cuda")
            for t in ("float16", "int8_float16", "int8", "float32"):
                if t in supported:
                    return "cuda", t
    except Exception:
        pass
    return "cpu", "int8"


def read_lines(path):
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        sys.exit(f"الملف مش موجود: {path}")
    lines = p.read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]


def fmt_time(t: float, srt: bool = False) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    sep = "," if srt else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def extract_audio(src: Path, dst: Path):
    """أي فيديو/صوت -> WAV 16kHz mono مع تنقية بسيطة وتوحيد مستوى الصوت."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src),
        "-vn", "-ac", "1", "-ar", "16000",
        "-af", "highpass=f=80,loudnorm",
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit("FFmpeg مش متنصب أو مش في الـ PATH. اقفل PowerShell وافتحها تاني.")
    except subprocess.CalledProcessError:
        sys.exit("FFmpeg فشل في قراءة الملف. اتأكد إنه فيديو أو صوت سليم.")


def build_prompt(lang, subject, terms):
    """الـ prompt بيعرّف الموديل بالمجال والمصطلحات (حد Whisper حوالي 224 توكن)."""
    if not terms and not subject:
        return None
    joined = ", ".join(terms)
    if lang == "ar":
        base = "محاضرة بالعربي المصري"
        if subject:
            base += f" عن {subject}"
        base += " فيها مصطلحات إنجليزية."
        text = base + (f" المصطلحات: {joined}." if terms else "")
    else:
        base = "A lecture" + (f" about {subject}." if subject else ".")
        text = base + (f" Terms: {joined}." if terms else "")
    return text[:700]


def detect_ar_en(model, wav_path, clips=5, clip_sec=30):
    """
    بيسمع كذا مقطع من أماكن مختلفة في المحاضرة (مش أول 30 ثانية بس)
    وبيقارن احتمال العربي بالإنجليزي، وبيتجاهل أي لغة تانية.
    """
    sr = 16000
    audio = decode_audio(str(wav_path), sampling_rate=sr)
    total = len(audio)
    clip_len = clip_sec * sr
    if total <= clip_len:
        starts = [0]
    else:
        starts = [int((total - clip_len) * i / (clips - 1)) for i in range(clips)]

    ar_score = en_score = 0.0
    for s in starts:
        clip = audio[s:s + clip_len]
        if len(clip) < sr * 3 or float(abs(clip).mean()) < 0.003:
            continue  # مقطع قصير أو ساكت
        try:
            _, _, probs = model.detect_language(clip)
        except Exception:
            continue
        p = dict(probs)
        ar_score += p.get("ar", 0.0)
        en_score += p.get("en", 0.0)

    total_score = ar_score + en_score
    if total_score == 0:
        return None, 0.0
    lang = "ar" if ar_score >= en_score else "en"
    return lang, max(ar_score, en_score) / total_score


def save_partial(path, payload):
    """حفظ ذري لملف التقدم، عشان لو العملية وقفت نقدر نكمل بـ --resume."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_partial(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        segs = data.get("segments") or []
        if segs and all("start" in x and "end" in x and "text" in x for x in segs):
            return data
    except Exception:
        pass
    return None


def clean_text(text: str, corrections: list[tuple[str, str]]) -> str:
    text = text.strip()
    # تطبيق التصحيحات (الأطول أولاً)
    for wrong, right in corrections:
        text = text.replace(wrong, right)
    # حذف التكرار الزائد: نفس الكلمة 3 مرات أو أكتر ورا بعض
    text = re.sub(r"\b(\S+)(?:\s+\1\b){2,}", r"\1", text)
    # تنظيف المسافات
    text = re.sub(r"\s{2,}", " ", text)
    return text


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Lecture transcription with Faster-Whisper")
    ap.add_argument("input", help="مسار الفيديو أو الصوت")
    ap.add_argument("--lang", default="auto",
                    help="auto (افتراضي: يحدد عربي ولا إنجليزي لوحده) / ar / en")
    ap.add_argument("--model", default=None,
                    help="small / medium / large-v3 / large-v3-turbo (الافتراضي: medium على CPU و large-v3 على GPU)")
    ap.add_argument("--glossary", help="ملف نصي بمصطلحات المادة (سطر لكل مصطلح)")
    ap.add_argument("--corrections", help="ملف تصحيحات بصيغة غلط=صح")
    ap.add_argument("--subject", default="", help="موضوع المحاضرة (اختياري)، مثلاً: أمراض الرئة")
    ap.add_argument("--out", default=None, help="اسم الملفات الناتجة (الافتراضي: اسم المحاضرة)")
    ap.add_argument("--cpu", action="store_true", help="اجبار التشغيل على المعالج (لو الكارت عمل مشاكل)")
    ap.add_argument("--lecture-id", default=None,
                    help="معرف المحاضرة اللي هيتكتب في JSON (الافتراضي: اسم ملف الخرج)")
    ap.add_argument("--resume", action="store_true",
                    help="يكمل من ملف التقدم <out>_transcript.partial.json لو موجود")
    ap.add_argument("--correct-terms", action="store_true",
                    help="بعد التفريغ: تصحيح المصطلحات بالـ LLM في ملف منفصل "
                         "<name>_transcript_corrected.json (الأصل مبيتعدلش؛ محتاج GEMINI_API_KEY)")
    ap.add_argument("--fallback-lang", default="ar", choices=["ar", "en", "none"],
                    help="اللغة الاحتياطية لو اكتشاف اللغة فشل (الافتراضي ar؛ none = وقف بخطأ)")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"الملف مش موجود: {src}")

    out_stem = Path(args.out) if args.out else src.with_suffix("")
    lecture_id = args.lecture_id or out_stem.name
    partial_path = out_stem.with_name(out_stem.name + "_transcript.partial.json")
    resumed = load_partial(partial_path) if args.resume else None
    resume_offset = float(resumed["segments"][-1]["end"]) if resumed else 0.0
    if resumed:
        print(f"استكمال من {fmt_time(resume_offset)} ({len(resumed['segments'])} مقطع محفوظ)")
    lang = None if args.lang == "auto" else args.lang

    # الجهاز والموديل
    device, compute = ("cpu", "int8") if args.cpu else pick_device_and_compute()
    model_name = args.model or ("large-v3" if device == "cuda" else "medium")
    print(f"الجهاز: {device} | الموديل: {model_name} | اللغة: {args.lang}")

    # مصطلحات وتصحيحات
    terms = read_lines(args.glossary)
    corrections = []
    for line in read_lines(args.corrections):
        if "=" in line:
            wrong, right = line.split("=", 1)
            corrections.append((wrong.strip(), right.strip()))
    corrections.sort(key=lambda p: len(p[0]), reverse=True)
    if terms:
        print(f"تم تحميل {len(terms)} مصطلح للـ prompt")

    # استخراج الصوت
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        print("جاري استخراج الصوت...")
        extract_audio(src, wav)

        print("جاري تحميل الموديل...")
        try:
            model = WhisperModel(model_name, device=device, compute_type=compute)
        except (ValueError, RuntimeError) as e:
            if device != "cuda":
                raise
            print(f"الكارت مقدرش يشغّل الموديل ({e}). هرجع للمعالج...")
            device, compute = "cpu", "int8"
            model_name = args.model or "medium"
            print(f"الجهاز: {device} | الموديل: {model_name}")
            model = WhisperModel(model_name, device=device, compute_type=compute)

        if lang is None:
            print("جاري تحديد اللغة (عربي ولا إنجليزي)...")
            lang, conf = detect_ar_en(model, wav)
            if lang is None:
                if args.fallback_lang == "none":
                    sys.exit("مقدرتش أحدد اللغة (الصوت ساكت أو مش واضح). جرّب --lang ar أو --lang en")
                lang = args.fallback_lang
                print(f"تنبيه: اكتشاف اللغة فشل، هستخدم اللغة الاحتياطية: {lang} "
                      "(غيّرها بـ --fallback-lang أو حدد --lang بنفسك)")
            name = "عربي" if lang == "ar" else "إنجليزي"
            print(f"اللغة المكتشفة: {name} (ثقة {conf:.0%})")
            if conf < 0.6:
                print("تنبيه: الثقة منخفضة. لو النتيجة غلط شغّل بـ --lang ar أو --lang en")

        prompt = build_prompt(lang, args.subject, terms)

        work_wav = wav
        if resume_offset > 0:
            work_wav = Path(tmp) / "audio_resume.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(resume_offset),
                            "-i", str(wav), "-ac", "1", "-ar", "16000", str(work_wav)], check=True)

        print("جاري التحويل لنص...")
        segments, info = model.transcribe(
            str(work_wav),
            language=lang,
            task="transcribe",
            beam_size=5,
            best_of=5,
            temperature=[0.0, 0.2, 0.4],        # لو الموديل اتلخبط يعيد بحرارة أعلى
            condition_on_previous_text=False,   # يمنع التكرار والهلوسة
            initial_prompt=prompt,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
        )

        results = list(resumed["segments"]) if resumed else []
        duration = resume_offset + (info.duration or 0)
        total = duration or 1
        last_save = time.time()
        try:
            for seg in segments:
                text = clean_text(seg.text, corrections)
                if not text:
                    continue
                start, end = seg.start + resume_offset, seg.end + resume_offset
                results.append({"start": round(start, 2), "end": round(end, 2), "text": text})
                if len(results) % 25 == 0 or time.time() - last_save > 30:
                    save_partial(partial_path, {"lecture_id": lecture_id, "source": src.name,
                        "language": lang, "duration": duration, "complete": False, "segments": results})
                    last_save = time.time()
                pct = min(100, int(end / total * 100))
                print(f"[{pct:3d}%] [{fmt_time(start)}] {text}")
        except KeyboardInterrupt:
            save_partial(partial_path, {"lecture_id": lecture_id, "source": src.name,
                "language": lang, "duration": duration, "complete": False, "segments": results})
            sys.exit(f"اتوقف. التقدم محفوظ في {partial_path} — كمل بنفس الأمر + --resume")

    # حفظ النتائج
    txt_path = out_stem.with_name(out_stem.name + "_transcript.txt")
    json_path = out_stem.with_name(out_stem.name + "_transcript.json")
    srt_path = out_stem.with_name(out_stem.name + "_transcript.srt")

    with open(txt_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(f"[{fmt_time(r['start'])} - {fmt_time(r['end'])}] {r['text']}\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"lecture_id": lecture_id, "source": src.name, "language": lang,
             "duration": duration, "segments": results},
            f, ensure_ascii=False, indent=2,
        )

    with open(srt_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(results, 1):
            f.write(f"{i}\n{fmt_time(r['start'], True)} --> {fmt_time(r['end'], True)}\n{r['text']}\n\n")

    partial_path.unlink(missing_ok=True)

    if args.correct_terms:
        # مرحلة اختيارية منفصلة: فشلها ميوقعش التفريغ، والأصل مبيتلمسش
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "RAG" / "rag"))
            import correct as correct_module
            data = {"lecture_id": lecture_id, "source": src.name,
                    "language": lang, "duration": duration, "segments": results}
            corrected = correct_module.correct_transcript(data)
            corrected_path = out_stem.with_name(out_stem.name + "_transcript_corrected.json")
            corrected_path.write_text(
                json.dumps(corrected, ensure_ascii=False, indent=2), encoding="utf-8")
            changed = sum(x["changed"] for x in corrected["segments"])
            print(f"تصحيح المصطلحات: اتعدل {changed} من {len(results)} مقطع -> {corrected_path}")
        except Exception as e:
            print(f"تنبيه: تصحيح المصطلحات فشل ({e})، والتفريغ الأصلي سليم زي ما هو.")

    print("\nخلصنا. الملفات:")
    print(" -", txt_path)
    print(" -", json_path, "(ده اللي هيدخل على الـ RAG)")
    print(" -", srt_path)


if __name__ == "__main__":
    main()
