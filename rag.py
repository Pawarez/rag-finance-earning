"""ถาม Qwen ผ่าน RAG ด้วย --chat หรือรันชุดคำถามและให้คะแนนการค้น"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description="ถาม Qwen หรือวัดผล Retrieval โดยใช้ดัชนีเดิม")
    parser.add_argument("chunk_set", help="naive, sentence, markdown, csv, json หรือ flat")
    parser.add_argument("--llm", action="store_true", help="ให้ Qwen ตอบด้วย (คะแนนยังวัดเฉพาะ Retrieval)")
    parser.add_argument("--chat", action="store_true", help="ถาม Qwen ผ่าน RAG ใน Terminal พิมพ์ exit เพื่อออก")
    parser.add_argument("--config", default="configs/rag.yaml", help="ไฟล์ตั้งค่า RAG")
    future = parser.add_argument_group("เตรียมไว้สำหรับอนาคต ยังไม่เปิดใช้งาน")
    future.add_argument("--hybrid", action="store_true", help="Dense + BM25")
    future.add_argument("--year", action="store_true", help="กรองปี")
    future.add_argument("--rerank", action="store_true", help="จัดอันดับใหม่")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    for flag in ("hybrid", "year", "rerank"):
        if getattr(args, flag):
            parser.error(f"--{flag} ยังไม่เปิดใช้งาน")

    # โหลดโมเดลและ ChromaDB เฉพาะเมื่อผ่านการตรวจคำสั่งแล้ว
    from src import pipeline

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    try:
        chunk_set = pipeline.configure_retrieval(cfg, args.chunk_set)
    except ValueError as exc:
        parser.error(str(exc))

    if args.chat:
        from src.generation.chat import chat

        try:
            chat(pipeline.Rag(cfg, chunk_set, use_llm=True))
        except (KeyboardInterrupt, EOFError):
            print()
        return

    from src.evaluation import retrieval_metrics

    method = cfg["retrieval"]["method"]
    short = chunk_set.removeprefix("table_aware_")
    cfg["runs_dir"] = Path(cfg["runs_dir"]) / method / short
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_id = f"{method}_{short}_{stamp}" + ("_llm" if args.llm else "")
    out = pipeline.cmd_run(cfg, chunk_set, run_id, pipeline.default_experiment(chunk_set),
                           use_llm=args.llm, overwrite=False)
    retrieval_metrics.main([
        "--run", str(out),
        "--benchmark", str(Path(cfg["data"]["questions"]).parent),
        "--chunks", cfg["data"]["chunks"].format(chunk_set=chunk_set),
    ])


if __name__ == "__main__":
    main()
