"""
build.py
สร้างชุดคำถาม + เฉลย + หลักฐาน (benchmark) จากข้อมูลที่ผ่าน ingestion แล้ว

ขั้นตอน
  1. หาค่าเฉลยจาก XBRL companyfacts (ค่าเต็ม ไม่ปัดเศษ) ตาม metric ใน configs/benchmark.yaml
  2. หาตำแหน่งของค่านั้นในตารางของ section ที่ถูก chunk (evidence location: เล่ม/ตาราง/แถว/คอลัมน์/ตำแหน่งตัวอักษร)
  3. จับคู่ evidence -> chunk_ids แยกตามชุด chunk (naive, table_aware_markdown, ...)
  4. สร้างคำถามจาก template หลายสำนวน (ค่าตรง, ผลต่าง, การเติบโต, margin, FCF, หลายปี, ข้ามบริษัท, ไม่มีคำตอบ)

วิธีใช้:  .venv\\Scripts\\python -m src.benchmark.build
ผลลัพธ์ (schema ใน schemas/, คำอธิบายใน docs/data_contract.md):
    data/benchmark/questions.jsonl     question_id, question (ไฟล์เดียวที่ส่งเข้าระบบ RAG ได้)
    data/benchmark/gold.jsonl          เฉลย ห้ามใส่ใน prompt
    data/benchmark/evidence.jsonl      หลักฐานแต่ละชิ้น + ตำแหน่งในเอกสาร
    data/benchmark/evidence_map.jsonl  evidence_id -> chunk_ids ต่อชุด chunk
    data/benchmark/dataset_info.json   สรุปจำนวน และอ้างอิงชุด chunk ที่ใช้
    data/samples/chunks_sample.jsonl   ตัวอย่าง 3 chunk สำหรับทดสอบระบบ
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from src.ingestion.run import load_companies, load_jsonl, sha256_file, write_json, write_jsonl
from src.ingestion.sections import section_blocks
from src.ingestion.tables import cell_span, parse_number

SCHEMA_VERSION = "1.0.0"
REFUSAL = "Not available in the provided 10-K filings."


def fy_label(end: str) -> int:
    """ปีงบของงวดที่สิ้นสุดวัน end (ตรงกับหลักของ manifest: ปีของวันสิ้นงวด)
    ปีบัญชีแบบ 52/53 สัปดาห์ที่จบต้นเดือนมกราคม (วันที่ 1-7) นับเป็นปีก่อนหน้า"""
    d = date.fromisoformat(end)
    return d.year - 1 if d.month == 1 and d.day <= 7 else d.year


def money(v_usd: float) -> str:
    v = v_usd / 1e6
    return f"{'-' if v < 0 else ''}${abs(v):,.0f} million"


# ---------------------------------------------------------------------------
# โหลดข้อมูลทั้งหมดที่ต้องใช้
# ---------------------------------------------------------------------------
class Data:
    def __init__(self, ing_cfg: dict):
        p = ing_cfg["paths"]
        interim, processed = Path(p["interim"]), Path(p["processed"])
        self.companies = load_companies(Path(p["companies"]))
        self.docs = defaultdict(list)  # ticker -> docs เรียงตามปี
        self.facts, self.blocks, self.contexts = {}, {}, {}
        for d in sorted(load_jsonl(Path(p["manifest"])), key=lambda d: d["fiscal_year"]):
            doc_id = d["doc_id"]
            fpath = interim / "facts" / f"{doc_id}.json"
            spath = interim / "sections" / f"{doc_id}.json"
            if not (fpath.exists() and spath.exists()):
                continue
            self.docs[d["ticker"]].append(d)
            self.facts[doc_id] = json.loads(fpath.read_text(encoding="utf-8"))
            self.contexts[doc_id] = json.loads(
                (interim / "facts" / f"{doc_id}.contexts.json").read_text(encoding="utf-8"))
            sec = json.loads(spath.read_text(encoding="utf-8"))
            all_blocks = load_jsonl(interim / "blocks" / f"{doc_id}.jsonl")
            by_key = {s["key"]: s for s in sec["sections"]}
            # เฉพาะ block ที่ถูก chunk จริง (section ที่เลือก + ตัดท้ายตาม stop_patterns)
            self.blocks[doc_id] = [b for k in sec["selected"]
                                   for b in section_blocks(all_blocks, by_key[k], ing_cfg["sections"])]
        # ดัชนี chunk ต่อชุด: chunk_set -> doc_id -> [metadata]
        self.chunk_files = sorted(processed.glob("chunks_*.jsonl"))
        self.chunks = {}
        for f in self.chunk_files:
            cset = f.stem.removeprefix("chunks_")
            idx = defaultdict(list)
            for c in load_jsonl(f):
                idx[c["metadata"]["doc_id"]].append({"chunk_id": c["chunk_id"], **c["metadata"]})
            self.chunks[cset] = idx
        self.dataset_info = processed / "dataset_info.json"

    def name(self, ticker: str) -> str:
        return self.companies.get(ticker, {}).get("short_name") or ticker

    def own_years(self, ticker: str) -> list[int]:
        return [d["fiscal_year"] for d in self.docs[ticker]]


# ---------------------------------------------------------------------------
# เฉลย + หลักฐาน
# ---------------------------------------------------------------------------
class EvidenceStore:
    def __init__(self, data: Data, metrics: dict):
        self.data, self.metrics = data, metrics
        self.items: dict[str, dict] = {}
        self.missing: list[str] = []
        self._cache: dict[tuple, str | None] = {}

    def find_fact(self, ticker: str, fy: int, m: dict):
        """หาค่าจาก companyfacts: ใช้เล่มของปีนั้นก่อน ไม่มีก็ใช้เล่มถัดไปที่ใกล้ที่สุด (ตัวเลขเปรียบเทียบ)"""
        docs = sorted([d for d in self.data.docs[ticker] if d["fiscal_year"] >= fy], key=lambda d: d["fiscal_year"])
        for d in docs:
            for concept in m["concepts"]:
                for f in self.data.facts[d["doc_id"]]:
                    if f["concept"] != concept or f["unit"] != m["unit"] or fy_label(f["end"]) != fy:
                        continue
                    if m["period"] == "duration":
                        if not f["start"]:
                            continue
                        days = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days
                        if not 340 <= days <= 380:
                            continue
                    elif f["start"]:
                        continue
                    return d, f
        return None, None

    @staticmethod
    def tag_matches(tags: list[dict], contexts: dict, m: dict, fact: dict) -> bool:
        """ป้าย inline XBRL ของช่องนี้คือตัวเลขเดียวกับเฉลยไหม
        ต้องตรงครบ 4 อย่าง: รายการบัญชี, งวดเวลา, เป็นยอดรวมทั้งบริษัท (ไม่แยกส่วนงาน), ค่า (ในระดับที่พิมพ์)"""
        for x in tags:
            c = contexts.get(x["context"]) or {}
            unit = 10 ** x["scale"]
            step = 0.01 if m["unit"] == "USD/shares" else unit  # ความละเอียดที่พิมพ์
            shown = abs(parse_number(x["text"]) or 0.0) * unit
            if (x["concept"].split(":")[-1] in m["concepts"] and c.get("dims") == 0
                    and (c.get("start"), c.get("end")) == (fact["start"], fact["end"])
                    and abs(shown - abs(fact["value"])) <= 0.5 * step + 1e-9):
                return True
        return False

    def locations(self, ticker: str, fy: int, m: dict, fact: dict) -> list[dict]:
        """ทุกช่องในตารางที่ใช้ตอบได้ (ทุกเล่มของบริษัทนั้น) นับเมื่อเข้าเกณฑ์ข้อใดข้อหนึ่ง
          1. ป้าย XBRL ยืนยันว่าเป็นตัวเลขเดียวกัน เช่นแถว "Total" ในตารางรายได้แยกส่วนงาน
          2. ชื่อแถวตรงกับที่ถาม + อยู่ในคอลัมน์ของปีนั้น + ค่าเท่ากัน เช่นเงินสดปลายงวดในงบกระแสเงินสด
        เลขเท่ากันอย่างเดียวไม่นับ เช่น "Total liabilities and equity" ไม่ใช่หลักฐานของ total assets"""
        rx = re.compile(m["label"], re.I)
        value, eps = fact["value"], m["unit"] == "USD/shares"
        out = []
        for d in self.data.docs[ticker]:
            contexts = self.data.contexts[d["doc_id"]]
            for b in self.data.blocks[d["doc_id"]]:
                if b["type"] != "table":
                    continue
                t = b["table"]
                year_col = t["columns"].index(str(fy)) if str(fy) in t["columns"] else None
                for i, r in enumerate(t["rows"]):
                    aligned = len(r["values"]) == len(t["columns"])
                    for j, v in enumerate(r["values"]):
                        if v is None:
                            continue
                        ok = self.tag_matches((r.get("ix") or [[]] * len(r["values"]))[j], contexts, m, fact)
                        if not ok and aligned and j == year_col:
                            same = (abs(abs(v) - abs(value)) < 0.006 if eps else
                                    t["scale"] > 1 and abs(abs(v) * t["scale"] - abs(value)) <= 0.5 * t["scale"])
                            ok = same and bool(rx.search(r["label"]) or (r.get("group") and rx.search(r["group"])))
                        if not ok:
                            continue
                        a, e = cell_span(t, i, j)
                        out.append({"doc_id": d["doc_id"], "section": b["section"], "block_idx": b["idx"],
                                    "row_idx": i, "col_idx": j, "statement": t["statement"],
                                    "table_title": t["title"], "row_label": r["label"], "cell_text": r["cells"][j],
                                    "char_start": b["char_start"] + a, "char_end": b["char_start"] + e})
        return out

    def get(self, ticker: str, fy: int, metric: str) -> str | None:
        """คืน evidence_id ของ (บริษัท, ปี, metric) หรือ None ถ้าหาค่า/ตำแหน่งไม่เจอ"""
        key = (ticker, fy, metric)
        if key in self._cache:
            return self._cache[key]
        m = self.metrics[metric]
        doc, f = self.find_fact(ticker, fy, m)
        ev_id = None
        if f is not None:
            locs = self.locations(ticker, fy, m, f)
            if locs:
                ev_id = f"ev-{ticker.lower()}-fy{fy}-{metric}"
                eps = m["unit"] == "USD/shares"
                self.items[ev_id] = {
                    "evidence_id": ev_id, "ticker": ticker, "fiscal_year": fy, "metric": metric,
                    "concept": f["concept"], "xbrl_unit": f["unit"], "value": f["value"],
                    "value_display": round(f["value"], 2) if eps else f["value"] / 1e6,
                    "unit": "USD per share" if eps else "USD millions",
                    "period_start": f["start"], "period_end": f["end"],
                    "source_doc_id": doc["doc_id"], "accession": doc["accession"], "locations": locs,
                }
            else:
                self.missing.append(f"{ticker} FY{fy} {metric}: เจอใน XBRL แต่ไม่เจอในตารางที่ chunk")
        else:
            self.missing.append(f"{ticker} FY{fy} {metric}: ไม่เจอใน XBRL")
        self._cache[key] = ev_id
        return ev_id

    def value(self, ev_id: str) -> float:
        return self.items[ev_id]["value_display"]

    def chunk_map(self, chunks: dict) -> list[dict]:
        """evidence_id -> chunk_ids ต่อชุด chunk
        table_aware: chunk ตารางที่มีแถวนั้น | naive: chunk ที่ช่วงข้อความครอบตัวเลขนั้นทั้งตัว"""
        out = []
        for ev_id, ev in sorted(self.items.items()):
            for cset, idx in sorted(chunks.items()):
                ids = []
                for loc in ev["locations"]:
                    for c in idx.get(loc["doc_id"], []):
                        if cset == "naive":
                            hit = c["char_start"] <= loc["char_start"] and loc["char_end"] <= c["char_end"]
                        else:
                            hit = (c["block_type"] == "table" and c["block_start"] == loc["block_idx"]
                                   and c["row_start"] <= loc["row_idx"] <= c["row_end"])
                        if hit and c["chunk_id"] not in ids:
                            ids.append(c["chunk_id"])
                out.append({"evidence_id": ev_id, "chunk_set": cset, "chunk_ids": ids})
        return out


# ---------------------------------------------------------------------------
# สร้างคำถาม
# ---------------------------------------------------------------------------
LOOKUP_DURATION = [
    "What was {co}'s {ph} in fiscal year {fy}?",
    "How much {ph} did {co} report for fiscal {fy}?",
    "According to {co}'s annual report, what was its {ph} for FY{fy}?",
]
LOOKUP_INSTANT = [
    "What was {co}'s {ph} at the end of fiscal year {fy}?",
    "How much {ph} did {co} report as of the end of fiscal {fy}?",
    "According to {co}'s balance sheet, what was its {ph} at fiscal year-end {fy}?",
]
CHANGE = [
    "By how much did {co}'s {ph} change from fiscal {a} to fiscal {b}?",
    "What was the dollar change in {co}'s {ph} between FY{a} and FY{b}?",
]
GROWTH = [
    "By what percentage did {co}'s {ph} grow from fiscal {a} to fiscal {b}?",
    "What was {co}'s year-over-year growth rate in {ph} for fiscal {b} compared with fiscal {a}?",
]
MARGIN = [
    "What was {co}'s {ph} in fiscal {fy}?",
    "What was {co}'s {ph} (as a percentage of total revenue) for FY{fy}?",
]
FCF = [
    "What was {co}'s free cash flow (operating cash flow minus capital expenditures) in fiscal {fy}?",
]
MULTI = [
    "What was {co}'s {ph} in each of fiscal years {ys}?",
    "List {co}'s {ph} for fiscal {ys}.",
]
CROSS = [
    "Which company reported higher {ph} in fiscal {fy}: {a} or {b}?",
    "In fiscal {fy}, did {a} or {b} have more {ph}?",
]


class QuestionBuilder:
    def __init__(self, data: Data, ev: EvidenceStore, cfg: dict):
        self.data, self.ev, self.cfg = data, ev, cfg
        self.seed = cfg["seed"]
        self.tol = {"type": "relative", "value": cfg["tolerance"]}
        self.questions: list[dict] = []
        self.gold: list[dict] = []
        self.seen: set[tuple] = set()

    def rng(self, key: str) -> random.Random:
        # สุ่มแบบคงที่ต่อ key: เพิ่มบริษัทใหม่แล้วคำถามของบริษัทเดิมไม่เปลี่ยน
        return random.Random(f"{self.seed}:{key}")

    def add(self, qid: str, question: str, gold: dict, split: str = "main", dedupe: tuple | None = None):
        if dedupe is not None:
            if dedupe in self.seen:
                return False
            self.seen.add(dedupe)
        base = {"question_id": qid, "split": split, "question_type": None, "answerable": True,
                "answer_type": None, "expected_answer": None, "expected_value": None, "expected_values": None,
                "unit": None, "tolerance": None, "fiscal_years": [], "tickers": [], "metric": None,
                "calculation": None, "evidence_ids": []}
        # ข้อที่แม่แบบกำกวม ใช้ถ้อยคำที่เขียนเองใน config แทน
        question = (self.cfg.get("question_text") or {}).get(qid, question)
        self.questions.append({"question_id": qid, "question": question})
        rec = {**base, **gold}
        self.gold.append({k: rec[k] for k in base})  # เรียง field ตาม schema
        return True

    def phrase(self, metric: str) -> str:
        return self.cfg["metrics"][metric]["phrase"]

    # ---- ประเภทคำถาม ----
    def lookup(self, t: str, fy: int, metric: str, split="main", qid=None) -> bool:
        ev = self.ev.get(t, fy, metric)
        if not ev:
            return False
        m = self.cfg["metrics"][metric]
        qid = qid or f"q-{t.lower()}-lookup-{metric}-fy{fy}"
        tpl = self.rng(qid).choice(LOOKUP_INSTANT if m["period"] == "instant" else LOOKUP_DURATION)
        item = self.ev.items[ev]
        v = item["value_display"]
        ans = (f"{'-' if v < 0 else ''}${abs(v):,.2f} per share" if item["unit"] == "USD per share"
               else money(item["value"]))
        return self.add(qid, tpl.format(co=self.data.name(t), ph=m["phrase"], fy=fy), {
            "question_type": "lookup", "answer_type": "number", "expected_answer": ans, "expected_value": v,
            "unit": item["unit"], "tolerance": self.tol, "fiscal_years": [fy], "tickers": [t],
            "metric": metric, "evidence_ids": [ev]}, split, ("lookup", t, metric, fy))

    def change(self, t: str, a: int, b: int, metric: str) -> bool:
        ea, eb = self.ev.get(t, a, metric), self.ev.get(t, b, metric)
        if not (ea and eb):
            return False
        va, vb = self.ev.value(ea), self.ev.value(eb)
        qid = f"q-{t.lower()}-change-{metric}-fy{a}-fy{b}"
        tpl = self.rng(qid).choice(CHANGE)
        d = vb - va
        ans = f"{'increased' if d >= 0 else 'decreased'} by ${abs(d):,.0f} million (from ${va:,.0f} million to ${vb:,.0f} million)"
        return self.add(qid, tpl.format(co=self.data.name(t), ph=self.phrase(metric), a=a, b=b), {
            "question_type": "change", "answer_type": "number", "expected_answer": ans, "expected_value": d,
            "expected_values": {str(a): va, str(b): vb}, "unit": "USD millions", "tolerance": self.tol,
            "fiscal_years": [a, b], "tickers": [t], "metric": metric,
            "calculation": f"{metric}[FY{b}] - {metric}[FY{a}]", "evidence_ids": [ea, eb]},
            dedupe=("change", t, metric, a, b))

    def growth(self, t: str, a: int, b: int, metric: str, split="main", qid=None) -> bool:
        ea, eb = self.ev.get(t, a, metric), self.ev.get(t, b, metric)
        if not (ea and eb) or self.ev.value(ea) == 0:
            return False
        va, vb = self.ev.value(ea), self.ev.value(eb)
        g = (vb / va - 1) * 100
        qid = qid or f"q-{t.lower()}-growth-{metric}-fy{a}-fy{b}"
        tpl = self.rng(qid).choice(GROWTH)
        return self.add(qid, tpl.format(co=self.data.name(t), ph=self.phrase(metric), a=a, b=b), {
            "question_type": "growth", "answer_type": "percent", "expected_answer": f"{g:.2f}%",
            "expected_value": round(g, 4), "expected_values": {str(a): va, str(b): vb}, "unit": "percent",
            "tolerance": self.tol, "fiscal_years": [a, b], "tickers": [t], "metric": metric,
            "calculation": f"({metric}[FY{b}] / {metric}[FY{a}] - 1) * 100", "evidence_ids": [ea, eb]},
            split, ("growth", t, metric, a, b))

    def margin(self, t: str, fy: int, name: str) -> bool:
        mc = self.cfg["margins"][name]
        en, ed = self.ev.get(t, fy, mc["numerator"]), self.ev.get(t, fy, mc["denominator"])
        if not (en and ed):
            return False
        vn, vd = self.ev.value(en), self.ev.value(ed)
        r = vn / vd * 100
        qid = f"q-{t.lower()}-margin-{name}-fy{fy}"
        tpl = self.rng(qid).choice(MARGIN)
        return self.add(qid, tpl.format(co=self.data.name(t), ph=mc["phrase"], fy=fy), {
            "question_type": "margin", "answer_type": "percent", "expected_answer": f"{r:.2f}%",
            "expected_value": round(r, 4), "expected_values": {mc["numerator"]: vn, mc["denominator"]: vd},
            "unit": "percent", "tolerance": self.tol, "fiscal_years": [fy], "tickers": [t], "metric": name,
            "calculation": f"{mc['numerator']}[FY{fy}] / {mc['denominator']}[FY{fy}] * 100",
            "evidence_ids": [en, ed]}, dedupe=("margin", t, name, fy))

    def fcf(self, t: str, fy: int) -> bool:
        eo, ec = self.ev.get(t, fy, "operating_cash_flow"), self.ev.get(t, fy, "capital_expenditures")
        if not (eo and ec):
            return False
        vo, vc = self.ev.value(eo), abs(self.ev.value(ec))
        qid = f"q-{t.lower()}-fcf-fy{fy}"
        return self.add(qid, FCF[0].format(co=self.data.name(t), fy=fy), {
            "question_type": "free_cash_flow", "answer_type": "number",
            "expected_answer": f"${vo - vc:,.0f} million", "expected_value": vo - vc,
            "expected_values": {"operating_cash_flow": vo, "capital_expenditures": vc}, "unit": "USD millions",
            "tolerance": self.tol, "fiscal_years": [fy], "tickers": [t], "metric": "free_cash_flow",
            "calculation": f"operating_cash_flow[FY{fy}] - capital_expenditures[FY{fy}]",
            "evidence_ids": [eo, ec]}, dedupe=("fcf", t, fy))

    def multi_year(self, t: str, years: list[int], metric: str) -> bool:
        evs = [self.ev.get(t, y, metric) for y in years]
        if not all(evs):
            return False
        vals = {str(y): self.ev.value(e) for y, e in zip(years, evs)}
        ys = ", ".join(map(str, years[:-1])) + f" and {years[-1]}"
        qid = f"q-{t.lower()}-multi_year-{metric}-fy{years[0]}-fy{years[-1]}"
        tpl = self.rng(qid).choice(MULTI)
        ans = "; ".join(f"FY{y}: ${v:,.0f} million" for y, v in vals.items())
        return self.add(qid, tpl.format(co=self.data.name(t), ph=self.phrase(metric), ys=ys), {
            "question_type": "multi_year", "answer_type": "number_list", "expected_answer": ans,
            "expected_values": vals, "unit": "USD millions", "tolerance": self.tol, "fiscal_years": years,
            "tickers": [t], "metric": metric, "evidence_ids": evs}, dedupe=("multi", t, metric, tuple(years)))

    def cross(self, a: str, b: str, fy: int, metric: str) -> bool:
        ea, eb = self.ev.get(a, fy, metric), self.ev.get(b, fy, metric)
        if not (ea and eb):
            return False
        va, vb = self.ev.value(ea), self.ev.value(eb)
        win = a if va >= vb else b
        qid = f"q-cross-{a.lower()}-{b.lower()}-{metric}-fy{fy}"
        tpl = self.rng(qid).choice(CROSS)
        na, nb = self.data.name(a), self.data.name(b)
        return self.add(qid, tpl.format(ph=self.phrase(metric), fy=fy, a=na, b=nb), {
            "question_type": "cross_company", "answer_type": "entity",
            "expected_answer": f"{self.data.name(win)} (${max(va, vb):,.0f} million vs ${min(va, vb):,.0f} million)",
            "expected_values": {a: va, b: vb}, "unit": "USD millions", "fiscal_years": [fy], "tickers": [a, b],
            "metric": metric, "calculation": f"argmax({metric}[{a}], {metric}[{b}])", "evidence_ids": [ea, eb]},
            dedupe=("cross", tuple(sorted([a, b])), metric, fy))

    def unanswerable(self, company: str, ticker: str | None, fy: int, metric: str, split="main", qid=None) -> bool:
        qid = qid or f"q-{(ticker or company).lower()}-unanswerable-{metric}-fy{fy}"
        tpl = self.rng(qid).choice(LOOKUP_DURATION)
        return self.add(qid, tpl.format(co=company, ph=self.phrase(metric), fy=fy), {
            "question_type": "unanswerable", "answerable": False, "answer_type": "refusal",
            "expected_answer": REFUSAL, "fiscal_years": [fy], "tickers": [ticker] if ticker else [],
            "metric": metric}, split, ("unans", company, metric, fy))

    # ---- รวมทุกประเภท ----
    def build(self):
        data, pc = self.data, self.cfg["per_company"]
        tickers = [t for t in data.companies if data.docs.get(t)]
        metrics = list(self.cfg["metrics"])

        # ชุดนำร่อง 4 ข้อ (ถ้ามีบริษัทนำร่อง)
        pt = self.cfg["pilot"]["ticker"]
        if data.docs.get(pt):
            fy = data.own_years(pt)[0]
            self.lookup(pt, fy, "revenue", "pilot", "q-pilot-01")
            self.lookup(pt, fy, "operating_cash_flow", "pilot", "q-pilot-02")
            self.growth(pt, fy - 1, fy, "revenue", "pilot", "q-pilot-03")
            self.unanswerable(data.name(pt), pt, fy - 10, "revenue", "pilot", "q-pilot-04")

        for k, t in enumerate(tickers):
            years = data.own_years(t)
            r = self.rng(t)
            for fy in years:
                n = 0
                for metric in r.sample(metrics, len(metrics)):
                    if n >= pc["lookup_per_year"]:
                        break
                    n += self.lookup(t, fy, metric)
            for qtype, fn in (("change", self.change), ("growth", self.growth)):
                n = 0
                for metric in r.sample(self.cfg["use"][qtype], len(self.cfg["use"][qtype])):
                    if n >= pc[qtype]:
                        break
                    b = r.choice(years)
                    n += fn(t, b - 1, b, metric)
            n = 0
            for name in r.sample(list(self.cfg["margins"]), len(self.cfg["margins"])):
                if n >= pc["margin"]:
                    break
                n += self.margin(t, r.choice(years), name)
            n = 0
            for fy in r.sample(years, len(years)):
                if n >= pc["free_cash_flow"]:
                    break
                n += self.fcf(t, fy)
            n = 0
            for metric in self.cfg["use"]["multi_year"]:
                if n >= pc["multi_year"]:
                    break
                n += self.multi_year(t, years, metric)
            if len(tickers) > 1:
                partner = tickers[(k + 1) % len(tickers)]
                common = sorted(set(years) & set(data.own_years(partner)), reverse=True)
                n = 0
                for metric in self.cfg["use"]["cross_company"]:
                    if n >= pc["cross_company"] or not common:
                        break
                    n += self.cross(t, partner, common[0], metric)
            for _ in range(pc["unanswerable"]):
                self.unanswerable(data.name(t), t, min(years) - 6, r.choice(["revenue", "net_income"]))
        latest = max((y for t in tickers for y in data.own_years(t)), default=2025)
        for name in self.cfg.get("unanswerable_outside_companies", []):
            self.unanswerable(name, None, latest - 1, "revenue")


def main(argv=None):
    ap = argparse.ArgumentParser(description="สร้าง benchmark: คำถาม + เฉลย + evidence map")
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--ingestion-config", default="configs/ingestion.yaml")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ing_cfg = yaml.safe_load(Path(args.ingestion_config).read_text(encoding="utf-8"))
    data = Data(ing_cfg)
    ev = EvidenceStore(data, cfg["metrics"])
    qb = QuestionBuilder(data, ev, cfg)
    qb.build()
    unknown = set(cfg.get("question_text") or {}) - {q["question_id"] for q in qb.questions}
    if unknown:
        raise SystemExit(f"question_text มี question_id ที่ไม่ได้ถูกสร้าง: {sorted(unknown)}")

    # เก็บเฉพาะ evidence ที่คำถามใช้จริง
    used = {e for g in qb.gold for e in g["evidence_ids"]}
    ev.items = {k: v for k, v in ev.items.items() if k in used}
    emap = ev.chunk_map(data.chunks)

    out = Path(cfg["out_dir"])
    order = {"pilot": 0, "main": 1}
    idx = sorted(range(len(qb.gold)), key=lambda i: (order[qb.gold[i]["split"]], qb.gold[i]["question_id"]))
    write_jsonl(out / "questions.jsonl", [qb.questions[i] for i in idx])
    write_jsonl(out / "gold.jsonl", [qb.gold[i] for i in idx])
    write_jsonl(out / "evidence.jsonl", list(ev.items.values()))
    write_jsonl(out / "evidence_map.jsonl", emap)

    empty = [f"{m['evidence_id']} @ {m['chunk_set']}" for m in emap if not m["chunk_ids"]]
    write_json(out / "dataset_info.json", {
        "dataset": "rag-finance-earning benchmark",
        "schema_version": SCHEMA_VERSION,
        "schemas": {"questions": "schemas/benchmark_question.schema.json",
                    "gold": "schemas/benchmark_gold.schema.json",
                    "evidence": "schemas/benchmark_evidence.schema.json",
                    "evidence_map": "schemas/benchmark_evidence_map.schema.json"},
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg,
        "chunks_dataset_info_sha256": sha256_file(data.dataset_info) if data.dataset_info.exists() else None,
        "chunk_sets": sorted(data.chunks),
        "counts": {
            "questions": len(qb.gold),
            "by_split": dict(Counter(g["split"] for g in qb.gold)),
            "by_type": dict(Counter(g["question_type"] for g in qb.gold)),
            "by_ticker": dict(Counter(t for g in qb.gold for t in g["tickers"])),
            "answerable": sum(g["answerable"] for g in qb.gold),
            "evidence": len(ev.items),
        },
        "evidence_without_chunks": empty,
        "skipped_facts": sorted(set(ev.missing)),
    })

    # ตัวอย่าง 3 chunk: หลักฐานของ q-pilot-01 ในชุด naive และ table_aware_markdown + chunk ข้อความ 1 ชิ้น
    samples = []
    pilot = next((g for g in qb.gold if g["question_id"] == "q-pilot-01"), None)
    if pilot:
        want = {m["chunk_set"]: m["chunk_ids"][0] for m in emap
                if m["evidence_id"] == pilot["evidence_ids"][0] and m["chunk_ids"]}
        for f in data.chunk_files:
            cset = f.stem.removeprefix("chunks_")
            if cset not in ("naive", "table_aware_markdown"):
                continue
            rows = load_jsonl(f)
            samples += [c for c in rows if c["chunk_id"] == want.get(cset)]
            if cset == "table_aware_markdown":
                samples += [next(c for c in rows if c["metadata"]["block_type"] == "text"
                                 and c["metadata"]["doc_id"] == samples[-1]["metadata"]["doc_id"])]
        write_jsonl(Path("data/samples/chunks_sample.jsonl"), samples)

    c = Counter(g["question_type"] for g in qb.gold)
    print(f"[benchmark] {len(qb.gold)} คำถาม | " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print(f"[benchmark] evidence {len(ev.items)} ชิ้น | evidence ที่ไม่มี chunk ในบางชุด: {len(empty)}")
    print(f"[benchmark] ข้าม {len(set(ev.missing))} ค่า (ดู skipped_facts ใน dataset_info.json)")
    print(f"[samples] {len(samples)} chunk -> data/samples/chunks_sample.jsonl")


if __name__ == "__main__":
    main()
