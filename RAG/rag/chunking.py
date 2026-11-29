"""تحميل ملف الترانسكربت وتقسيمه لأجزاء محتفظة بالتوقيتات."""
import json

from config import CHUNK_WORDS, OVERLAP_WORDS


def load_transcript(path):
    # utf-8-sig علشان لو الملف اتحفظ من محرر على Windows بعلامة BOM
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    if not data.get("segments"):
        raise ValueError("الملف مفيهوش segments")
    return data


def make_chunks(segments, max_words=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """يجمّع الـ segments المتتالية لحد max_words، مع تداخل بين كل جزء واللي بعده."""
    # segment أطول من الحد بيتقسم، وكل حتة بتاخد توقيت الـ segment كله
    pieces = []
    for s in segments:
        words = s["text"].split()
        for i in range(0, len(words), max_words):
            part = words[i:i + max_words]
            pieces.append({"start": s["start"], "end": s["end"],
                           "text": " ".join(part), "n": len(part)})

    chunks, current, count, fresh = [], [], 0, 0

    def flush():
        chunks.append({"index": len(chunks),
                       "start": current[0]["start"],
                       "end": current[-1]["end"],
                       "text": " ".join(p["text"] for p in current)})

    for piece in pieces:
        if current and count + piece["n"] > max_words:
            if fresh:
                flush()
            # التداخل: آخر segments من الجزء اللي فات، لو ليها مكان
            tail, tail_count = [], 0
            for p in reversed(current):
                if tail_count + p["n"] > overlap or tail_count + p["n"] + piece["n"] > max_words:
                    break
                tail.insert(0, p)
                tail_count += p["n"]
            current, count, fresh = tail, tail_count, 0
        current.append(piece)
        count += piece["n"]
        fresh += 1

    if current and fresh:
        flush()
    return chunks
