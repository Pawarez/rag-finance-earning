"""
validate.py
ตรวจผลลัพธ์ของ ingestion
  1. chunk_id ไม่ซ้ำ, ข้อความไม่ว่าง, metadata แบน (str/int/float/bool เท่านั้น)
  2. ทุก chunk ไม่เกิน 256 token (นับใหม่ด้วย tokenizer ของ MiniLM)
  3. ตัวเลขในงบการเงินหลักตรงกับ XBRL ของเล่มเดียวกัน (อัตราการจับคู่ต่องบ) 2 แหล่ง
     - inline: แท็ก ix:nonFraction ในไฟล์ HTML เล่มเดียวกัน (ตรวจว่า parser อ่านตารางถูก)
     - companyfacts: API ของ SEC (แหล่งเฉลย; ไม่มีตัวเลขแยกส่วนงาน/ยอดยกมาเก่า จึงต่ำกว่า)
  4. รายได้รวมปีล่าสุดในงบกำไรขาดทุน = ค่า Revenue ใน XBRL
  5. งบหลักทีละช่อง: ค่า, เครื่องหมาย, ปี และหน่วย ตรงกับแท็ก inline XBRL ของช่องนั้น (check_cells)
  6. ทุกแถวข้อมูลของทุกตารางยังอยู่ครบหลังตัดเป็น chunk ทั้ง 5 รูปแบบ (check_rows)
ข้อ 3-5 ตรวจตารางหลังขั้นจัดตาราง (data/interim/blocks) ข้อ 1, 2, 6 ตรวจไฟล์ chunk (data/processed)

วิธีใช้:  .venv\\Scripts\\python -m src.ingestion.validate
ผลลัพธ์: data/interim/validation_report.json 
exit code 1 เมื่อข้อมูลเสียจริง: ข้อ 1-2 ไม่ผ่าน, ค่าหรือเครื่องหมายผิด, แถวหรือตัวเลขหายหลังตัด
ส่วนปี/หน่วยที่ไม่ตรง และแถวที่ถูกตัดคร่อมชิ้น พิมพ์ว่าไม่ผ่านพร้อมตัวอย่างให้คนตรวจ
"""
import argparse
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

from .chunker import render_row
from .run import load_jsonl
from .sections import section_blocks
from .tables import parse_number
from .tokenizer import count_tokens_batch
from .xbrl import REVENUE_CONCEPTS, annual_fact

PRIMARY = {"income_statement", "comprehensive_income", "balance_sheet", "cash_flow", "equity"}
REVENUE_LABEL = re.compile(r"^(total\s+)?(net\s+)?(revenues?|sales)\b", re.I)  # Apple/Amazon ใช้ "Total net sales"


def check_chunks(path: Path, max_tokens: int) -> dict:
    chunks = load_jsonl(path)
    ids = Counter(c["chunk_id"] for c in chunks)
    dup = [k for k, v in ids.items() if v > 1]
    ntok = count_tokens_batch([c["text"] for c in chunks])
    over = [(c["chunk_id"], n) for c, n in zip(chunks, ntok) if n > max_tokens]
    empty = [c["chunk_id"] for c in chunks if not c["text"].strip()]
    bad_meta = [c["chunk_id"] for c in chunks
                if any(not isinstance(v, (str, int, float, bool)) for v in c["metadata"].values())]
    return {
        "file": str(path), "n_chunks": len(chunks),
        "tokens_max": max(ntok, default=0), "tokens_mean": round(sum(ntok) / max(1, len(ntok)), 1),
        "duplicate_ids": dup[:20], "over_limit": over[:20], "empty": empty[:20], "bad_metadata": bad_meta[:20],
        "ok": not (dup or over or empty or bad_meta),
    }


def check_xbrl(doc: dict, interim: Path) -> dict | None:
    facts_path = interim / "facts" / f"{doc['doc_id']}.json"
    sec_path = interim / "sections" / f"{doc['doc_id']}.json"
    blocks_path = interim / "blocks" / f"{doc['doc_id']}.jsonl"
    if not (facts_path.exists() and sec_path.exists() and blocks_path.exists()):
        return None
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    inline_path = interim / "facts" / f"{doc['doc_id']}.inline.json"
    inline = json.loads(inline_path.read_text(encoding="utf-8")) if inline_path.exists() else []
    # ตัวเลขที่พิมพ์ในเอกสารและติดแท็ก XBRL (ค่าสัมบูรณ์ ปัด 2 ตำแหน่ง)
    inline_display = {round(abs(f["display"]), 2) for f in inline}
    selected = set(json.loads(sec_path.read_text(encoding="utf-8"))["selected"])
    blocks = load_jsonl(blocks_path)

    # ค่าใน XBRL ทั้งหมดของเล่มนี้ (ค่าสัมบูรณ์) แยกเป็นเงิน กับต่อหุ้น
    money = {abs(f["value"]) for f in facts if f["unit"] == "USD"}
    per_share = {round(abs(f["value"]), 2) for f in facts if f["unit"] == "USD/shares"}
    shares = {abs(f["value"]) for f in facts if f["unit"] == "shares"}

    per_statement: dict[str, list[int]] = {}
    per_statement_inline: dict[str, list[int]] = {}
    unmatched: list[str] = []
    revenue = None
    for b in blocks:
        if b["type"] != "table" or b.get("section") not in selected:
            continue
        t = b["table"]
        if t["statement"] not in PRIMARY:
            continue
        scale = t["scale"]
        scaled = {round(v / scale) for v in money} | {round(v / scale) for v in shares}
        stat = per_statement.setdefault(t["statement"], [0, 0])
        stat_in = per_statement_inline.setdefault(t["statement"], [0, 0])
        for r in t["rows"]:
            for v, cell in zip(r["values"], r["cells"]):
                if v is None or v == 0 or "%" in cell:
                    continue
                if "per share" in r["label"].lower() or (abs(v) < 100 and "." in cell):
                    hit = round(abs(v), 2) in per_share
                else:
                    hit = round(abs(v)) in scaled
                stat[0] += hit
                stat[1] += 1
                hit_in = round(abs(v), 2) in inline_display
                stat_in[0] += hit_in
                stat_in[1] += 1
                if not hit_in and len(unmatched) < 15:
                    unmatched.append(f"{t['statement']}: {r['label']} = {cell}")
            # รายได้รวมของปีล่าสุด (คอลัมน์ที่เป็นปีงบของเล่มนี้)
            if (revenue is None and t["statement"] == "income_statement" and REVENUE_LABEL.match(r["label"])
                    and str(doc["fiscal_year"]) in t["columns"] and len(r["values"]) == len(t["columns"])):
                v = r["values"][t["columns"].index(str(doc["fiscal_year"]))]
                if v is not None:
                    revenue = {"label": r["label"], "table_value": v * scale}

    xf = annual_fact(facts, REVENUE_CONCEPTS, doc["period_end"])
    rev_check = {"table": revenue, "xbrl": xf and {"concept": xf["concept"], "value": xf["value"]}}
    rev_check["ok"] = bool(revenue and xf and abs(revenue["table_value"] - xf["value"]) <= 0.005 * abs(xf["value"]))
    def rates(d):
        return {k: {"matched": m, "total": n, "rate": round(m / n, 3) if n else None} for k, (m, n) in d.items()}

    return {
        "doc_id": doc["doc_id"],
        "match_rate_inline": rates(per_statement_inline),
        "match_rate_companyfacts": rates(per_statement),
        "statements_found": sorted(per_statement),
        "unmatched_examples": unmatched,
        "revenue_check": rev_check,
    }


BEGIN_RE = re.compile(r"\bbeginning\b", re.I)  # แถวยอดต้นงวด = ยอดปลายปีก่อน
LABEL_DATE_RE = re.compile(r"\b[A-Z][a-z]{2,8}\.? \d{1,2}, (20\d{2})\b")
MAX_EXAMPLES = 40


def _new_stat() -> dict:
    return {"cells": 0, "no_tag": 0, "value_ok": 0, "value_bad": 0,
            "sign_same": 0, "sign_presentation": 0, "sign_bad": 0,
            "year_ok": 0, "year_bad": 0, "year_not_claimed": 0, "unit_ok": 0, "unit_bad": 0}


def check_cells(doc: dict, interim: Path) -> dict | None:
    """ตรวจงบหลักทีละช่อง: ค่าที่ตารางหลังขั้นที่ 5 อ่านได้ (data/interim/blocks) เทียบกับแท็ก inline XBRL ของช่องเดียวกัน
    ปี        : ปีของคอลัมน์ต้องตรงกับช่วงเวลาใน contextRef (แถวยอดต้นงวดต้องเป็นปลายปีก่อน)
                งบส่วนของผู้ถือหุ้นที่คอลัมน์ไม่ใช่ปี ใช้วันที่ในชื่อแถว ถ้าไม่มีด้วยนับเป็น year_not_claimed (ไม่ถือว่าผ่าน)
    เครื่องหมาย: sign_same = ตรงกับ XBRL (รวม sign="-")
                sign_presentation = ตรงข้ามกับ XBRL แต่ต้นฉบับพิมพ์วงเล็บแบบเดียวกับที่ตารางอ่านได้
                                    (XBRL เก็บ "เงินที่จ่าย" เป็นค่าบวก งบพิมพ์เป็นค่าลบ)
                sign_bad = ไม่ตรงกับวงเล็บที่พิมพ์ในต้นฉบับ
    หน่วย     : ตัวคูณของตารางต้องเท่ากับ scale ของแท็กที่เป็นเงิน"""
    paths = [interim / "facts" / f"{doc['doc_id']}.contexts.json", interim / "sections" / f"{doc['doc_id']}.json",
             interim / "blocks" / f"{doc['doc_id']}.jsonl"]
    if not all(p.exists() for p in paths):
        return None
    ctxs = json.loads(paths[0].read_text(encoding="utf-8"))
    selected = set(json.loads(paths[1].read_text(encoding="utf-8"))["selected"])
    stats: dict[str, dict] = {}
    examples: dict[str, list[str]] = {"no_tag": [], "value_bad": [], "sign_bad": [], "year_bad": [], "unit_bad": []}
    presentation: Counter = Counter()

    for b in load_jsonl(paths[2]):
        if b["type"] != "table" or b.get("section") not in selected or b["table"]["statement"] not in PRIMARY:
            continue
        t = b["table"]
        st = stats.setdefault(t["statement"], _new_stat())
        cols = t["columns"]
        for r in t["rows"]:
            aligned = len(cols) == len(r["values"])
            for j, (v, cell) in enumerate(zip(r["values"], r["cells"])):
                if v is None or "%" in cell:
                    continue
                tags = r["ix"][j]
                where = f"{doc['doc_id']} {t['statement']}: {r['label']} [{cols[j] if aligned else j}] = {cell}"
                if not tags:
                    if v != 0:  # ขีด "—" ที่ไม่มีแท็กไม่มีอะไรให้เทียบ
                        st["cells"] += 1
                        st["no_tag"] += 1
                        examples["no_tag"].append(where)
                    continue
                st["cells"] += 1
                # ช่องหนึ่งอาจมีแท็กซ้อนกัน (ค่าเดียวหลาย concept) ใช้ตัวที่ค่าตรงกัน
                shown = [(x, abs(parse_number(x["text"]) or 0.0)) for x in tags]
                tag = next((x for x, d in shown if abs(d - abs(v)) < 1e-6), None)
                if tag is None:
                    st["value_bad"] += 1
                    examples["value_bad"].append(f"{where} | XBRL {[x['text'] for x in tags]}")
                    continue
                st["value_ok"] += 1

                # ---- เครื่องหมาย ----
                xneg, printed_neg = tag["sign"] == "-", tag["paren"] or tag["text"][:1] in ("-", "−", "(")
                if v != 0:
                    if (v < 0) != printed_neg:
                        st["sign_bad"] += 1
                        examples["sign_bad"].append(f"{where} | ต้นฉบับพิมพ์{'ติดลบ' if printed_neg else 'บวก'}")
                    elif (v < 0) == xneg:
                        st["sign_same"] += 1
                    else:
                        st["sign_presentation"] += 1
                        presentation[f"{t['statement']}: {tag['concept']}"] += 1

                # ---- หน่วย ----
                if tag["unit"] == "usd":
                    ok = abs(t["scale"] - 10 ** tag["scale"]) < 1e-9
                    st["unit_ok" if ok else "unit_bad"] += 1
                    if not ok:
                        examples["unit_bad"].append(f"{where} | ตัวคูณ {t['scale']:g} แต่ XBRL scale {tag['scale']}")

                # ---- ปี ----
                ctx = ctxs.get(tag["context"]) or {}
                instant = ctx.get("start") is None
                m = LABEL_DATE_RE.search(r["label"])
                if aligned and cols[j].isdigit():
                    want = int(cols[j]) - (1 if instant and BEGIN_RE.search(r["label"]) else 0)
                elif m and instant:
                    want = int(m[1])
                else:
                    st["year_not_claimed"] += 1
                    continue
                end = date.fromisoformat(ctx["end"]) if ctx.get("end") else None
                ok = end is not None and end.year == want
                if ok and not instant:  # ค่าของทั้งปีต้องครอบ ~1 ปี ไม่ใช่ไตรมาสเดียว
                    ok = 340 <= (end - date.fromisoformat(ctx["start"])).days <= 380
                st["year_ok" if ok else "year_bad"] += 1
                if not ok:
                    examples["year_bad"].append(f"{where} | XBRL {ctx.get('start')}..{ctx.get('end')}")
    return {"doc_id": doc["doc_id"], "statements": stats, "sign_presentation_concepts": dict(presentation),
            "examples": {k: v[:MAX_EXAMPLES] for k, v in examples.items() if v},
            "n_failed": {k: len(v) for k, v in examples.items() if v}}


def _row_values_lost(row: dict, line: str, fmt: str) -> bool:
    """แถวที่เขียนออกมาแล้วมีตัวเลขครบทุกช่องหรือไม่ (JSON อาจทับกันถ้าชื่อคอลัมน์ซ้ำ)"""
    if fmt == "json":
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return True
        vals = obj["values"] if "values" in obj else [v for k, v in obj.items() if k != "item"]
        return len(vals) < len(row["cells"])
    text = line.replace('"', "")
    need = Counter(c.replace('"', "") for c in row["cells"])
    return any(text.count(c) < n for c, n in need.items())


def check_rows(docs: list[dict], interim: Path, processed: Path, sec_cfg: dict) -> list[dict]:
    """ตรวจว่าเลขไม่หายหลังตัด: ทุกแถวข้อมูลของทุกตารางใน Item ที่เลือก ต้องอยู่ครบทั้งบรรทัดใน chunk ของตารางนั้น
    อย่างน้อย 1 ชิ้น และชิ้นนั้นต้องบอกช่วงแถว (row_start-row_end) ครอบแถวนี้ด้วย
    split = แถวเดียวยาวเกินชิ้นจึงถูกตัดคร่อมหลายชิ้น (เนื้อหาครบเมื่อต่อกัน แต่ไม่ผ่านเกณฑ์)"""
    tables = {}
    for doc in docs:
        sec = json.loads((interim / "sections" / f"{doc['doc_id']}.json").read_text(encoding="utf-8"))
        by_key = {s["key"]: s for s in sec["sections"]}
        blocks = load_jsonl(interim / "blocks" / f"{doc['doc_id']}.jsonl")
        for k in sec["selected"]:
            for b in section_blocks(blocks, by_key[k], sec_cfg):
                if b["type"] == "table":
                    tables[(doc["doc_id"], b["idx"])] = b["table"]
    out = []
    for path in sorted(processed.glob("chunks_table_aware_*.jsonl")):
        fmt = path.stem.removeprefix("chunks_table_aware_")
        by_table: dict[tuple, list[dict]] = {}
        for c in load_jsonl(path):
            m = c["metadata"]
            if m["block_type"] == "table":
                by_table.setdefault((m["doc_id"], m["block_start"]), []).append(c)
        res = {"format": fmt, "tables": len(tables), "tables_without_chunk": sum(k not in by_table for k in tables),
               "rows": 0, "ok": 0, "split": 0, "missing": 0, "values_lost": 0,
               "label_rows": 0, "label_rows_split": 0, "label_rows_missing": 0, "examples": []}
        for key, t in tables.items():
            chunks = [(set(c["text"].split("\n")), c["metadata"]["row_start"], c["metadata"]["row_end"],
                       c["text"]) for c in by_table.get(key, [])]
            # เนื้อหาทุกชิ้นต่อกัน (ไม่รวมหัวตาราง) แบบไม่มีช่องว่าง ใช้แยก "ถูกตัดคร่อมชิ้น" ออกจาก "หาย"
            head = len(table_head_lines(chunks))
            joined = re.sub(r"\s+", "", "".join("".join(tx.split("\n")[head:]) for *_, tx in chunks))
            for i, r in enumerate(t["rows"]):
                line = render_row(r, t, fmt)
                if not r["cells"]:  # แถวหัวกลุ่ม ไม่มีตัวเลข
                    if line:
                        res["label_rows"] += 1
                        if not any(line in ls for ls, *_ in chunks):
                            whole = re.sub(r"\s+", "", line) in joined
                            res["label_rows_split" if whole else "label_rows_missing"] += 1
                    continue
                res["rows"] += 1
                if any(line in ls and lo <= i <= hi for ls, lo, hi, _ in chunks):
                    if _row_values_lost(r, line, fmt):
                        res["values_lost"] += 1
                        kind = "ตัวเลขไม่ครบ"
                    else:
                        res["ok"] += 1
                        continue
                else:
                    kind = "ถูกตัดคร่อมชิ้น" if re.sub(r"\s+", "", line) in joined else "หาย"
                    res["split" if kind == "ถูกตัดคร่อมชิ้น" else "missing"] += 1
                res["examples"].append(f"{key[0]} block {key[1]} แถว {i} ({kind}): {line[:110]}")
        res["examples"] = res["examples"][:MAX_EXAMPLES]
        out.append(res)
    return out


def table_head_lines(chunks: list[tuple]) -> list[str]:
    """บรรทัดหัวตารางที่ซ้ำเหมือนกันต้นทุกชิ้นของตารางเดียวกัน"""
    if len(chunks) < 2:
        return []
    out = []
    for lines in zip(*(tx.split("\n") for *_, tx in chunks)):
        if len(set(lines)) > 1:
            break
        out.append(lines[0])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ingestion.yaml")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    interim, processed = Path(paths["interim"]), Path(paths["processed"])
    max_tok = cfg["chunking"]["max_seq_tokens"]

    report = {"chunk_files": [check_chunks(p, max_tok) for p in sorted(processed.glob("chunks_*.jsonl"))],
              "xbrl": [], "cells": []}
    docs = sorted(load_jsonl(Path(paths["manifest"])), key=lambda d: d["doc_id"])
    for doc in docs:
        r = check_xbrl(doc, interim)
        if r:
            report["xbrl"].append(r)
        c = check_cells(doc, interim)
        if c:
            report["cells"].append(c)
    report["rows"] = check_rows(docs, interim, processed, cfg["sections"])

    out = interim / "validation_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for f in report["chunk_files"]:
        print(f"[{'ผ่าน' if f['ok'] else 'ไม่ผ่าน'}] {Path(f['file']).name}: {f['n_chunks']} chunks, "
              f"token สูงสุด {f['tokens_max']}, เฉลี่ย {f['tokens_mean']}")
    for x in report["xbrl"]:
        def fmt(d):
            return ", ".join(f"{k} {v['rate']:.0%}" for k, v in d.items() if v["rate"] is not None) or "ไม่พบงบหลัก"
        rc = x["revenue_check"]
        print(f"[xbrl] {x['doc_id']}: revenue {'ตรง' if rc['ok'] else 'ไม่ตรง'}")
        print(f"       inline       : {fmt(x['match_rate_inline'])}")
        print(f"       companyfacts : {fmt(x['match_rate_companyfacts'])}")
    # ---- ตรวจทีละช่องในงบหลัก รวมทุกเล่ม แยกตามงบ ----
    total: dict[str, Counter] = {}
    for c in report["cells"]:
        for s, st in c["statements"].items():
            total.setdefault(s, Counter()).update(st)
    grand = sum(total.values(), Counter())
    for s, st in [*sorted(total.items()), ("รวม", grand)]:
        print(f"[ช่อง] {s}: {st['cells']} ช่อง | ค่าผิด {st['value_bad']}, ไม่มีแท็กให้เทียบ {st['no_tag']} | "
              f"เครื่องหมายตรง XBRL {st['sign_same']}, ต่างแบบการแสดงผล {st['sign_presentation']}, ผิด {st['sign_bad']} | "
              f"ปีถูก {st['year_ok']}, ผิด {st['year_bad']}, ตารางไม่ได้บอกปี {st['year_not_claimed']} | "
              f"หน่วยถูก {st['unit_ok']}, ผิด {st['unit_bad']}")
    for kind in ("value_bad", "sign_bad", "year_bad", "unit_bad", "no_tag"):
        ex = [e for c in report["cells"] for e in c["examples"].get(kind, [])]
        for e in ex[:5]:
            print(f"       {kind}: {e}")

    # ---- เลขไม่หายหลังตัด ----
    for r in report["rows"]:
        bad = r["rows"] - r["ok"]
        print(f"[แถว] {r['format']}: ตารางที่ไม่มี chunk {r['tables_without_chunk']}/{r['tables']} | "
              f"{r['ok']}/{r['rows']} แถวอยู่ครบในชิ้นเดียว ({'ผ่าน' if not bad else 'ไม่ผ่าน'}) | "
              f"ตัดคร่อมชิ้น {r['split']}, หาย {r['missing']}, ตัวเลขไม่ครบ {r['values_lost']} | "
              f"แถวที่มีแต่ชื่อ {r['label_rows']}: ตัดคร่อมชิ้น {r['label_rows_split']}, หาย {r['label_rows_missing']}")
        for e in r["examples"][:3]:
            print(f"       {e}")
    print(f"รายงานเต็ม: {out}")
    broken = (grand["value_bad"] + grand["sign_bad"]
              + sum(r["tables_without_chunk"] + r["missing"] + r["values_lost"] + r["label_rows_missing"] for r in report["rows"]))
    sys.exit(0 if all(f["ok"] for f in report["chunk_files"]) and not broken else 1)


if __name__ == "__main__":
    main()
