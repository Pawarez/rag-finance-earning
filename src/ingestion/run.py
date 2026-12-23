"""
run.py
รัน ingestion ทั้งหมด: manifest -> parse -> clean -> แบ่ง Item -> normalize ตาราง -> chunk -> JSONL

วิธีใช้ (จากโฟลเดอร์โปรเจกต์):
    .venv\\Scripts\\python -m src.ingestion.run
    .venv\\Scripts\\python -m src.ingestion.run --docs msft-10k-fy2024     # ทำเฉพาะบางเล่ม
    .venv\\Scripts\\python -m src.ingestion.validate                       # ตรวจผลลัพธ์

ผลลัพธ์ (รายละเอียดใน docs/data_contract.md):
    data/interim/blocks/{doc_id}.jsonl       block ที่ทำความสะอาดแล้ว (ตารางมีฉบับ normalize)
    data/interim/sections/{doc_id}.json      ตำแหน่งและชื่อของทุก Item ที่หาเจอ
    data/interim/clean_text/{doc_id}.txt     ข้อความที่ clean แล้วทั้งเล่ม (char_start/char_end อ้างถึงไฟล์นี้)
    data/interim/facts/{doc_id}.json         ตัวเลข XBRL จาก companyfacts ของเล่มนั้น
    data/interim/facts/{doc_id}.inline.json  ตัวเลขที่ติดแท็ก inline XBRL ในไฟล์ HTML
    data/processed/chunks_{chunk_set}.jsonl  chunk_set = naive, table_aware_markdown, table_aware_sentence, ...
    data/processed/dataset_info.json         สรุปชุดข้อมูล: เวอร์ชัน schema, เอกสาร, ไฟล์, จำนวน, sha256
"""
import argparse
import csv
import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import yaml
from bs4 import XMLParsedAsHTMLWarning

from .chunker import build_clean_text, chunk_set_name, finalize, naive_chunks, table_aware_chunks
from .clean import clean_blocks
from .parse_html import parse_html
from .sections import section_blocks, select_sections, split_sections
from .tables import normalize_all_tables
from .tokenizer import EMBED_MODEL
from .xbrl import contexts, facts_for_accession, inline_facts

# 10-K แบบ inline XBRL ขึ้นต้นด้วย <?xml ... ทำให้ bs4 เตือนทุกเล่ม (อ่านเป็น HTML ถูกต้องแล้ว)
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

SCHEMA_VERSION = "1.0.0"  # เวอร์ชันของ schemas/chunk.schema.json ที่ไฟล์ผลลัพธ์นี้ทำตาม
COMPANY_FIELDS = ("company", "short_name", "sector", "industry")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_companies(path: Path) -> dict:
    if not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["ticker"].upper(): r for r in csv.DictReader(f)}


def process_doc(doc: dict, html: str, cfg: dict, interim: Path):
    """ประมวลผล 10-K หนึ่งเล่ม คืน (blocks, sections, selected section keys, clean_text)"""
    blocks = clean_blocks(parse_html(html), cfg.get("clean"))
    # บางบริษัทไม่มีหัวข้อ Item ในเนื้อหา -> ใช้หัวข้อเริ่ม/จบที่กำหนดใน config
    overrides = (cfg["sections"].get("overrides") or {}).get(doc["ticker"].upper())
    sections = split_sections(blocks, overrides)
    normalize_all_tables(blocks)
    clean_text = build_clean_text(blocks)
    selected = select_sections(sections, cfg["sections"])

    doc_id = doc["doc_id"]
    write_jsonl(interim / "blocks" / f"{doc_id}.jsonl", blocks)
    write_json(interim / "sections" / f"{doc_id}.json",
               {"doc_id": doc_id, "selected": selected, "sections": sections})
    (interim / "clean_text").mkdir(parents=True, exist_ok=True)
    (interim / "clean_text" / f"{doc_id}.txt").write_text(clean_text, encoding="utf-8", newline="\n")
    (interim / "facts").mkdir(parents=True, exist_ok=True)
    write_json(interim / "facts" / f"{doc_id}.inline.json", inline_facts(html))
    write_json(interim / "facts" / f"{doc_id}.contexts.json", contexts(html))
    return blocks, sections, selected, clean_text


def main(argv=None):
    ap = argparse.ArgumentParser(description="ingestion pipeline: 10-K HTML -> chunks JSONL")
    ap.add_argument("--config", default="configs/ingestion.yaml")
    ap.add_argument("--docs", nargs="*", help="doc_id ที่ต้องการ (ไม่ใส่ = ทุกเล่มใน manifest)")
    ap.add_argument("--manifest", help="override path ของ manifest")
    ap.add_argument("--out-root", help="override โฟลเดอร์ผลลัพธ์ (interim/processed อยู่ข้างใน)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # ให้ console ของ Windows แสดงภาษาไทยได้

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    interim, processed = Path(paths["interim"]), Path(paths["processed"])
    if args.out_root:
        interim, processed = Path(args.out_root) / "interim", Path(args.out_root) / "processed"
    manifest = Path(args.manifest or paths["manifest"])
    if not manifest.exists():
        raise SystemExit(f"ไม่พบ {manifest} - รัน scripts/download_10k.py ก่อน")

    companies = load_companies(Path(paths["companies"]))
    docs = sorted(load_jsonl(manifest), key=lambda d: d["doc_id"])
    if args.docs:
        docs = [d for d in docs if d["doc_id"] in set(args.docs)]

    ch_cfg = cfg["chunking"]
    ta_cfg = ch_cfg["table_aware"]
    formats = list(dict.fromkeys([ta_cfg["default_format"]] + ta_cfg.get("formats", [])))
    sets: dict[str, list[dict]] = {"naive": []}
    sets.update({chunk_set_name("table_aware", f): [] for f in formats})
    doc_rows = []

    for doc in docs:
        # ชื่อบริษัท/sector/industry ใช้ตามทะเบียน companies.csv (ชื่อใน SEC เป็นตัวพิมพ์ใหญ่ล้วน)
        comp = companies.get(doc["ticker"].upper(), {})
        doc = {**doc, "company_sec_name": doc.get("company"),
               **{k: comp[k] for k in COMPANY_FIELDS if comp.get(k)}}
        html = Path(doc["local_path"]).read_text(encoding="utf-8", errors="replace")
        blocks, sections, selected, clean_text = process_doc(doc, html, cfg, interim)

        xbrl_path = Path(paths["raw_xbrl"]) / f"{doc['ticker'].upper()}.json"
        if xbrl_path.exists():
            write_json(interim / "facts" / f"{doc['doc_id']}.json",
                       facts_for_accession(xbrl_path, doc["accession"]))

        by_key = {s["key"]: s for s in sections}
        for key in selected:
            s = by_key[key]
            sec_blocks = section_blocks(blocks, s, cfg["sections"])
            sets["naive"] += naive_chunks(doc, clean_text, sec_blocks, s, ch_cfg["naive"])
            for fmt in formats:
                sets[chunk_set_name("table_aware", fmt)] += table_aware_chunks(doc, sec_blocks, s, ta_cfg, fmt)

        found = [s["key"] for s in sections if s["key"] not in ("cover", "full")]
        if not selected:
            print(f"[เตือน] {doc['doc_id']}: ไม่ได้ chunk section ใดเลย (หาหัวข้อ Item ไม่เจอ? ดู sections.overrides ใน config)")
        n_tables = sum(by_key[k]["n_tables"] for k in selected)
        print(f"[doc] {doc['doc_id']}: {len(blocks)} blocks | Item ที่เจอ {len(found)} อัน | "
              f"เลือก {selected} | ตาราง {n_tables}")
        doc_rows.append({"doc_id": doc["doc_id"], "ticker": doc["ticker"], "fiscal_year": doc["fiscal_year"],
                         "sections_found": found, "sections_chunked": selected,
                         "source_sha256": doc.get("sha256")})

    # ลบไฟล์ chunk เก่า (เช่นชื่อแบบเดิม) ก่อนเขียนชุดใหม่ ไม่ให้มีไฟล์ค้างปนกัน
    processed.mkdir(parents=True, exist_ok=True)
    for old in processed.glob("chunks_*.jsonl"):
        old.unlink()
    files = {}
    for cset, chunks in sets.items():
        path = processed / f"chunks_{cset}.jsonl"
        write_jsonl(path, finalize(chunks))
        files[cset] = {"file": path.name, "n_chunks": len(chunks), "sha256": sha256_file(path),
                       "strategy": "naive" if cset == "naive" else "table_aware",
                       "table_format": None if cset == "naive" else cset.removeprefix("table_aware_")}
        print(f"[chunks] {cset}: {len(chunks)} -> {path}")

    write_json(processed / "dataset_info.json", {
        "dataset": "rag-finance-earning chunks",
        "schema": "schemas/chunk.schema.json",
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_tokenizer": EMBED_MODEL,
        "default_chunk_sets": {"C_naive": "naive",
                               "E_table_aware": chunk_set_name("table_aware", ta_cfg["default_format"])},
        "config": cfg,
        "documents": doc_rows,
        "chunk_sets": files,
    })


if __name__ == "__main__":
    main()
