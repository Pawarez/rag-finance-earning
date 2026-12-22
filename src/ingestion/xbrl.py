"""
xbrl.py
อ่านไฟล์ companyfacts (data/raw_xbrl/{TICKER}.json) แล้วดึงเฉพาะตัวเลขที่รายงานใน 10-K เล่มที่สนใจ
(กรองด้วยเลข accession) ใช้ตรวจความถูกต้องของตาราง และใช้สร้างเฉลยตอนวัดผล
"""
import json
import re
from datetime import date
from pathlib import Path

REVENUE_CONCEPTS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"]


def facts_for_accession(companyfacts_path: Path, accession: str) -> list[dict]:
    data = json.loads(Path(companyfacts_path).read_text(encoding="utf-8"))
    out = []
    for taxonomy, concepts in data.get("facts", {}).items():
        for concept, body in concepts.items():
            for unit, items in body.get("units", {}).items():
                for f in items:
                    if f.get("accn") != accession:
                        continue
                    out.append({"taxonomy": taxonomy, "concept": concept, "label": body.get("label"),
                                "unit": unit, "value": f["val"], "start": f.get("start"), "end": f["end"],
                                "fy": f.get("fy"), "fp": f.get("fp"), "form": f.get("form"),
                                "frame": f.get("frame")})
    return out


CONTEXT_RE = re.compile(r"<xbrli:context\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</xbrli:context>", re.I | re.S)
PERIOD_RE = re.compile(r"<xbrli:(startDate|endDate|instant)>\s*(\d{4}-\d{2}-\d{2})", re.I)


def contexts(html: str) -> dict[str, dict]:
    """ช่วงเวลาของทุก contextRef: id -> {start, end} (ค่า ณ วันใดวันหนึ่ง เช่นงบดุล จะมี start = None)
    dims = จำนวนมิติ (เช่น แยกตามส่วนงาน) 0 = ตัวเลขรวมของบริษัท"""
    out = {}
    for m in CONTEXT_RE.finditer(html):
        p = {k.lower(): v for k, v in PERIOD_RE.findall(m[2])}
        out[m[1]] = {"start": p.get("startdate"), "end": p.get("enddate") or p.get("instant"),
                     "dims": len(re.findall(r"<xbrldi:(?:explicit|typed)Member", m[2], re.I))}
    return out


IX_RE = re.compile(r"<ix:nonFraction\b([^>]*)>(.*?)</ix:nonFraction>", re.I | re.S)
ATTR_RE = re.compile(r'([\w:-]+)\s*=\s*"([^"]*)"')
TAG_RE = re.compile(r"<[^>]+>")


def inline_facts(html: str) -> list[dict]:
    """ดึงตัวเลขทุกตัวที่ติดแท็ก ix:nonFraction ในไฟล์ 10-K
    display = ตัวเลขตามที่พิมพ์ในเอกสาร (หลัง scale แล้ว เช่น 245,122 ล้าน -> 245122)
    value   = ค่าจริงหน่วยเต็ม (display x 10^scale, ติดลบถ้ามี sign="-")"""
    out = []
    for m in IX_RE.finditer(html):
        attrs = {k.lower(): v for k, v in ATTR_RE.findall(m[1])}
        text = TAG_RE.sub("", m[2]).replace(",", "").replace("\xa0", "").strip()
        try:
            display = float(text) if text not in ("", "-", "—") else 0.0
        except ValueError:
            continue
        scale = int(attrs.get("scale", "0") or 0)
        sign = -1 if attrs.get("sign") == "-" else 1
        out.append({"concept": attrs.get("name"), "context": attrs.get("contextref"),
                    "unit": attrs.get("unitref"), "display": display,
                    "value": sign * display * 10 ** scale, "scale": scale})
    return out


def annual_fact(facts: list[dict], concepts: list[str], period_end: str) -> dict | None:
    """หาค่ารายปี (ช่วงเวลา ~1 ปี สิ้นสุดวัน period_end) ของ concept แรกที่เจอ"""
    for concept in concepts:
        for f in facts:
            if f["concept"] != concept or f["end"] != period_end or not f["start"]:
                continue
            days = (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days
            if 340 <= days <= 380:
                return f
    return None
