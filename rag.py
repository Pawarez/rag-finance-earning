# ทางเข้าเดียวของระบบ RAG
#
#     python rag.py index                    สร้างดัชนี (ทำครั้งเดียวต่อชุด chunk)
#     python rag.py ask "What was ...?"      ถามหนึ่งข้อ
#     python rag.py chat                     ถามต่อเนื่อง พิมพ์ exit เพื่อออก
#     python rag.py run                      รันคำถามทั้งชุดและให้คะแนน
#
# ตัวเลือกที่ใช้บ่อย
#     --chunk-set naive    เปลี่ยนชุด chunk (naive, sentence, markdown, csv, json, flat)
#     --no-llm             ค้นอย่างเดียว ไม่เรียกโมเดล (ใช้กับ ask และ run)
#     --subset tune        รันเฉพาะชุดจูน (ใช้กับ run)
#     --resume             ทำต่อจากรอบที่ค้าง ใช้คู่กับ --run-id (ใช้กับ run)
import argparse
import json
import sys

from src.config import load_config
from src.experiment import run_experiment
from src.generation.chat import chat
from src.indexing.build import build_index
from src.rag_system import answer, load_rag
from src.retrieval import get_retriever


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        cfg = load_config(args.config, args.chunk_set)
        get_retriever(cfg["retrieval"])  # ตรวจตัวเลือกก่อนโหลดโมเดล
    except ValueError as error:
        parser.error(str(error))

    if args.command == "index":
        build_index(cfg)
    elif args.command == "ask":
        ask(load_rag(cfg, use_llm=not args.no_llm), args.question)
    elif args.command == "chat":
        start_chat(cfg)
    elif args.command == "run":
        run_experiment(cfg, not args.no_llm, args.run_id, args.experiment, args.overwrite,
                       args.resume, args.subset, args.limit)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ระบบ RAG ถาม-ตอบจากงบการเงิน 10-K")
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {"index": "สร้างดัชนี (ทำครั้งเดียวต่อชุด chunk)", "ask": "ถามหนึ่งข้อ",
                    "chat": "ถามต่อเนื่อง พิมพ์ exit เพื่อออก", "run": "รันคำถามทั้งชุดและให้คะแนน"}
    for name, description in descriptions.items():
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument("--config", default="configs/rag.yaml")
        command.add_argument("--chunk-set", help="ถ้าไม่ใส่ ใช้ค่าใน config")
        if name in ("ask", "run"):
            command.add_argument("--no-llm", action="store_true", help="ค้นอย่างเดียว ไม่เรียกโมเดล")
        if name == "ask":
            command.add_argument("question")
        if name == "run":
            command.add_argument("--run-id", help="ถ้าไม่ใส่ ตั้งชื่อตามวันเวลา")
            command.add_argument("--experiment", help="ชื่อชุดทดลองตาม schema เช่น C, E1")
            existing = command.add_mutually_exclusive_group()
            existing.add_argument("--overwrite", action="store_true", help="เขียนทับรอบที่ชื่อซ้ำ")
            existing.add_argument("--resume", action="store_true", help="ทำต่อจากรอบเดิม (ใช้คู่กับ --run-id)")
            command.add_argument("--subset", choices=["all", "tune"], default="all", help="tune = เฉพาะชุดจูน 91 ข้อ")
            command.add_argument("--limit", type=int, help="รันแค่กี่ข้อแรก")
    return parser


def ask(rag: dict, question: str) -> None:
    result = answer(rag, question)
    if "error" in result:
        raise SystemExit(f"เรียกโมเดลไม่สำเร็จ: {result['error']}")
    print("=== Question ===\n" + question)
    if "answer" in result:
        print("\n=== Answer ===\n" + result["answer"])
    else:
        print("\n=== Prompt (ไม่ได้เรียกโมเดล) ===\n" + result["prompt"])
    print("\n=== Sources ===\n" + json.dumps(result["citations"], indent=2, ensure_ascii=False))
    print(f"\nค้นมา {len(result['results'])} ชิ้น | ใส่ใน context {len(result['citations'])} ชิ้น "
          f"| {result['context_tokens']} token")


def start_chat(cfg: dict) -> None:
    try:
        chat(load_rag(cfg))
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
