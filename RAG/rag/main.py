"""تجربة الـ RAG من الـ terminal.

python main.py index sample_transcript.json --id lec_1
python main.py search --id lec_1 "يعني ايه Pneumothorax"
python main.py notes --id lec_1
python main.py quiz --id lec_1 --count 5
"""
import argparse
import json
import sys
from pathlib import Path

import generate
import store
from chunking import load_transcript, make_chunks

OUT = Path("outputs")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="فهرسة ترانسكربت")
    p.add_argument("file")
    p = sub.add_parser("search", help="بحث في المحاضرة")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=3)
    p = sub.add_parser("notes", help="توليد الملخص")
    p = sub.add_parser("quiz", help="توليد كويز")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--topic", help="كويز على موضوع معين بس")
    for s in sub.choices.values():
        s.add_argument("--id", required=True, help="lecture_id")
    args = parser.parse_args()

    if args.cmd == "index":
        chunks = make_chunks(load_transcript(args.file)["segments"])
        store.save_chunks(args.id, chunks)
        print(f"اتفهرس {len(chunks)} جزء للمحاضرة {args.id}")
    elif args.cmd == "search":
        for c in store.search(args.id, args.query, args.k):
            print(f"\n[{c['start']} - {c['end']} ث] جزء {c['index']}\n{c['text']}")
    else:
        OUT.mkdir(exist_ok=True)
        if args.cmd == "notes":
            path = OUT / f"{args.id}_notes.md"
            path.write_text(generate.make_notes(store.all_chunks(args.id)), encoding="utf-8")
        else:
            chunks = (store.search(args.id, args.topic, k=6) if args.topic
                      else store.all_chunks(args.id))
            quiz = generate.make_quiz(args.id, chunks, args.count)
            path = OUT / f"{args.id}_quiz.json"
            path.write_text(json.dumps(quiz, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"اتحفظ في {path}")


if __name__ == "__main__":
    main()
