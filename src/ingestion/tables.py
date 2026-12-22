"""
tables.py
แปลงตาราง HTML ดิบ (มีช่องว่างคั่น, "$" แยกช่อง, ")" แยกช่อง) ให้เป็นตารางที่สะอาด

ผลลัพธ์ของ normalize_table:
{
  "title": "INCOME STATEMENTS",           # ชื่อตาราง/งบ จากบรรทัดก่อนหน้าตาราง
  "statement": "income_statement",        # ประเภทงบมาตรฐาน (หรือ "other")
  "unit": "USD millions", "scale": 1e6,   # หน่วยและตัวคูณ
  "header": ["Year Ended June 30,", "2024 2023 2022"],  # หัวตารางทุกแถว (ข้อความ)
  "columns": ["2024", "2023", "2022"],    # ชื่อคอลัมน์ของค่า
  "years": [2024, 2023, 2022],
  "rows": [{"label": "Total revenue", "cells": ["245,122", ...], "values": [245122.0, ...]}]
}
กติกาตัวเลข: (247) -> -247, — -> 0, "$" ตัดทิ้ง (หน่วยอยู่ใน unit แล้ว)
"""
import re

YEAR_RE = re.compile(r"\b(19[89]\d|20\d{2})\b")
UNIT_RE = re.compile(r"\bin\s+(millions|thousands|billions)\b", re.I)
DASHES = {"—", "–", "-", "−", "——", "— —"}
# วงเล็บที่บอกหน่วย เช่น "(In millions, except per share amounts)"
UNIT_PAREN_RE = re.compile(r"\(([^()]*\bin\s+(?:millions|thousands|billions)\b[^()]*)\)", re.I)
# หน่วยเงินล้วน ไม่มีข้อยกเว้นต่อท้าย เช่น "In millions", "Dollars in millions", "$ in millions"
PLAIN_UNIT_RE = re.compile(r"\(?\s*((u\.s\.\s+)?dollars\s+|\$\s*)?in\s+(millions|thousands|billions)\s*\)?:?", re.I)
SCALES = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}
FOOTNOTE_RE = re.compile(r"^\(?\d{1,2}\)|^\*")
# หัวข้อ Note ของงบการเงิน เช่น "Note 11 - Debt" (NVIDIA) หรือ "NOTE 4 — INVESTMENTS" (Microsoft)
NOTE_RE = re.compile(r"^note\s+\d{1,2}\s*[-–—:.]\s*\S", re.I)
TITLE_MAX_LEN = 300  # ประโยคนำตาราง เช่น "The following is a summary of ..." ใช้เป็นชื่อได้

# ประเภทงบหลัก: ตรวจ comprehensive ก่อน income เพราะชื่อมีคำว่า income ทั้งคู่
STATEMENT_PATTERNS = [
    ("comprehensive_income", r"comprehensive\s+income"),
    ("income_statement", r"income\s+statements?|statements?\s+of\s+(income|operations|earnings)"),
    ("balance_sheet", r"balance\s+sheets?|statements?\s+of\s+financial\s+position"),
    ("cash_flow", r"cash\s+flows?"),
    # Tesla: "Statements of Redeemable Noncontrolling Interests and Equity"
    ("equity", r"(stockholders|shareholders)['’]?\s+equity|statements?\s+of\s+.*\bequity$"),
]


def classify_statement(title: str) -> str:
    t = (title or "").lower()
    # ชื่องบจริงเป็นหัวข้อสั้น ๆ; ประโยคยาวที่แค่เอ่ยถึงงบ (เช่นใน Note) ไม่นับเป็นงบหลัก
    if len(t) > 100:
        return "other"
    for name, pat in STATEMENT_PATTERNS:
        if re.search(pat, t):
            return name
    return "other"


def parse_number(s: str) -> float | None:
    """แปลงข้อความในช่องตารางเป็นตัวเลข: '$ (1,234.5)' -> -1234.5, '—' -> 0, '12%' -> 12.0"""
    t = s.replace("$", "").replace(",", "").replace(" ", "")
    if not t:
        return None
    if t in DASHES:
        return 0.0
    neg = "(" in t and ")" in t
    t = t.replace("(", "").replace(")", "").replace("%", "")
    if t[:1] in ("-", "−"):
        neg, t = True, t[1:]
    if not re.fullmatch(r"\d+(\.\d+)?|\.\d+", t):
        return None
    v = float(t)
    return -v if neg else v


def format_number(v: float, src: str) -> str:
    """แสดงตัวเลขที่ normalize แล้ว คงจำนวนทศนิยมตามต้นฉบับ เช่น '(247)' -> '-247'"""
    m = re.search(r"\.(\d+)", src)
    dec = len(m[1]) if m else 0
    out = f"{v:,.{dec}f}"
    if out.startswith("-0") and v == 0:
        out = out[1:]
    return out + ("%" if "%" in src else "")


def is_year(s: str) -> bool:
    return bool(re.fullmatch(r"(19[89]\d|20\d{2})", s.strip()))


def logical_cells_ix(row: list[dict]) -> tuple[list[str], list[list[dict]]]:
    """รวมช่องที่ถูกแยกในการจัดหน้า: '$' + '1,234' -> '$1,234', '(247' + ')' -> '(247)', '12' + '%' -> '12%'
    คืน (ข้อความแต่ละช่อง, แท็ก XBRL ที่อยู่ในช่องนั้น) ยาวเท่ากัน"""
    out: list[str] = []
    ix: list[list[dict]] = []
    prefix = ""
    for c in row:
        t = c["text"].strip()
        if not t:
            continue
        if t in ("$", "(", "$(", "($"):
            prefix += t
            continue
        if re.fullmatch(r"\)?%?\)?", t) and out:
            out[-1] += t
            continue
        out.append(prefix + t)
        ix.append(c.get("ix", []))
        prefix = ""
    return out, ix


def logical_cells(row: list[dict]) -> list[str]:
    return logical_cells_ix(row)[0]


def _num_value(s: str) -> bool:
    return parse_number(s) is not None and not is_year(s)


def find_unit(texts: list[str]) -> tuple[str, float, str]:
    """คืน (หน่วยแบบย่อ, ตัวคูณ, ข้อความต้นฉบับที่เจอหน่วย)"""
    for t in texts:
        m = UNIT_RE.search(t)
        if m:
            word = m[1].lower()
            return f"USD {word}", SCALES[word], t
    return "", 1.0, ""


def unit_label(unit: str, source: str, cells: list[str], tags: list[dict]) -> str:
    """ข้อความหน่วยที่จะแสดงในหัวตารางของ chunk
    - ตารางที่เป็นเงินล้วน -> แบบย่อ เช่น "USD millions"
    - ตารางที่มีหน่วยอื่นปน (ต่อหุ้น, จำนวนหุ้น, ข้อยกเว้น) -> ข้อความตามต้นฉบับ
      เช่น "USD (In millions, except per share amounts)" ไม่งั้น EPS 11.86 จะถูกอ่านเป็น 11.86 ล้าน
    cells = ทุกช่องในตาราง, tags = แท็ก XBRL ทุกตัวในตาราง (ใช้ดูว่ามีหน่วยอะไรบ้าง)"""
    if not unit:
        return ""
    kinds = {x["unit"] for x in tags}
    mixed = bool(kinds & {"shares", "usd_per_share"})
    if not source:  # ต้นฉบับไม่เขียนหน่วย (รู้จาก scale ของ XBRL) -> บอกหน่วยของแต่ละชนิดตามแท็ก
        if not mixed:
            return unit
        words = {0: "units", 3: "thousands", 6: "millions", 9: "billions"}
        parts = []
        share_scales = {x["scale"] for x in tags if x["unit"] == "shares"}
        if share_scales:
            parts.append("shares in " + "/".join(words.get(s, f"10^{s}") for s in sorted(share_scales)))
        if "usd_per_share" in kinds:
            parts.append("per-share amounts in USD")
        return f"{unit} ({'; '.join(parts)})"
    # หน่วยเขียนไว้ในหัวคอลัมน์ เช่น "Number of RSUs (in thousands)" -> แสดงทุกคอลัมน์ที่บอกหน่วย
    in_cells = list(dict.fromkeys(c for c in cells if UNIT_RE.search(c)))
    paren = UNIT_PAREN_RE.search(source)
    phrase = paren[1].strip() if paren else UNIT_RE.search(source)[0]
    # ต้นฉบับบางที่เขียนติดกัน เช่น "Number ofRSUs(in thousands)"
    if source in in_cells and mixed and (len(in_cells) > 1 or re.match(r"(aggregate|amount|number|shares)", source, re.I)):
        phrase = "; ".join(re.sub(r"(?<=\S)\(", " (", c) for c in in_cells)
    if not mixed and PLAIN_UNIT_RE.fullmatch(phrase):
        return unit
    return f"USD ({phrase})" if "usd" in kinds else phrase


def normalize_table(block: dict, context: list[str]) -> dict:
    """block = table block จาก parser, context = ข้อความ text block ก่อนหน้า (ใกล้สุดอยู่ท้าย list)"""
    pairs = [(r, ix) for r, ix in (logical_cells_ix(r) for r in block["rows"]) if r]
    rows = [r for r, _ in pairs]
    ix_rows = [ix for _, ix in pairs]  # แท็ก XBRL ต่อช่อง คู่กับ rows (ไม่มีผลต่อข้อความ)

    # ---- หัวตาราง: แถวบนสุดจนถึงแถวสุดท้ายที่มีปี ก่อนแถวตัวเลขแถวแรก ----
    first_num = next((i for i, r in enumerate(rows) if any(_num_value(c) for c in r[1:] or r)), len(rows))
    year_rows = [i for i in range(first_num) if any(YEAR_RE.search(c) for c in rows[i])]
    if year_rows:
        n_hdr = year_rows[-1] + 1
    elif first_num > 0 and len(rows[0]) >= 2:
        n_hdr = 1
    else:
        n_hdr = 0
    if n_hdr == len(rows):  # ทุกแถวถูกมองเป็นหัว = ตารางข้อความที่แค่มีปีอยู่ในประโยค ไม่ใช่หัวตาราง
        n_hdr = 0
    header_rows, body = rows[:n_hdr], rows[n_hdr:]

    columns: list[str] = []
    if header_rows:
        last = header_rows[-1]
        cols = last[1:] if (len(last) > 1 and not YEAR_RE.search(last[0])) else last
        # ถ้าเป็นคอลัมน์ปี เช่น "June 30, 2024" ให้เหลือแค่ "2024"
        columns = [YEAR_RE.search(c)[0] if YEAR_RE.search(c) and len(c) <= 25 else c for c in cols]
    years = sorted({int(c) for c in columns if is_year(c)}, reverse=True)

    norm_rows = []
    group = ""  # หัวกลุ่มปัจจุบัน เช่น "Revenue" (แถวที่มีแต่ชื่อ ไม่มีตัวเลข)
    for r, ix in zip(body, ix_rows[n_hdr:]):
        label, vals = (r[0], r[1:]) if parse_number(r[0]) is None else ("", r)
        tags = ix[len(r) - len(vals):]
        nums = [parse_number(v) for v in vals]
        cells = [format_number(n, v) if n is not None else v for n, v in zip(nums, vals)]
        if not cells:
            group = label.rstrip(": ")
            norm_rows.append({"label": label, "cells": [], "values": [], "group": ""})
            continue
        # ix = แท็ก XBRL ของแต่ละค่า (list ว่างถ้าไม่มี) ใช้ตรวจปี/เครื่องหมายใน validate
        norm_rows.append({"label": label, "cells": cells, "values": nums, "group": group,
                          "ix": tags})
        if re.match(r"^total\b", label, re.I):
            group = ""  # แถว Total ปิดกลุ่ม

    # ---- ชื่อตาราง และหน่วย จากบรรทัดก่อนหน้า (ข้ามบรรทัดหน่วยอย่าง "(In millions)") ----
    all_cells = [c for r in rows for c in r]
    unit, scale, unit_source = find_unit(all_cells + context[::-1][:3])
    if not unit and block.get("ix_scales"):
        # ไม่มีบรรทัดหน่วย -> ใช้ scale ส่วนใหญ่ของแท็ก inline XBRL ในตาราง (ดอลลาร์เท่านั้น)
        top = max(block["ix_scales"], key=block["ix_scales"].get)
        word = {"3": "thousands", "6": "millions", "9": "billions"}.get(top)
        if word:
            unit, scale = f"USD {word}", SCALES[word]
    title = ""
    for t in context[::-1][:3]:
        # ข้ามบรรทัดหน่วย "(In millions)" และเชิงอรรถของตารางก่อนหน้า "(1) In fiscal ..."
        if re.fullmatch(r"\(.*\)", t) or UNIT_RE.search(t[:40]) or FOOTNOTE_RE.match(t):
            continue
        if len(t) <= TITLE_MAX_LEN:
            title = t
        break
    return {
        "title": title,
        "statement": classify_statement(title),
        "unit": unit,
        "scale": scale,
        "unit_source": unit_source,  # ข้อความต้นฉบับที่บอกหน่วย
        "unit_label": "",            # ข้อความหน่วยในหัวตารางของ chunk เติมใน normalize_all_tables
        "header": [" ".join(r) for r in header_rows],
        "columns": columns,
        "years": years,
        "rows": norm_rows,
        "raw_rows": rows,  # ข้อความตามต้นฉบับ (ยังไม่ normalize) ใช้กับ naive chunking
        "n_header_rows": n_hdr,  # rows[i] คู่กับ raw_rows[n_header_rows + i]
    }


def raw_table_text(t: dict) -> str:
    """ตารางในรูปข้อความดิบตามต้นฉบับ แถวละบรรทัด (ส่วนหนึ่งของ clean text ของเอกสาร)"""
    return "\n".join(" ".join(r) for r in t["raw_rows"])


def body_row_span(t: dict, i: int) -> tuple[int, int]:
    """ตำแหน่ง (start, end) ของแถวเนื้อหาที่ i ภายในข้อความของตาราง (raw_table_text)"""
    k = t["n_header_rows"] + i
    start = sum(len(" ".join(r)) + 1 for r in t["raw_rows"][:k])
    return start, start + len(" ".join(t["raw_rows"][k]))


def cell_span(t: dict, i: int, j: int) -> tuple[int, int]:
    """ตำแหน่งของค่าคอลัมน์ที่ j ในแถวเนื้อหาที่ i ภายในข้อความของตาราง"""
    k = t["n_header_rows"] + i
    raw = t["raw_rows"][k]
    idx = j + (1 if t["rows"][i]["label"] else 0)  # ข้ามช่องชื่อแถว
    start = body_row_span(t, i)[0] + sum(len(c) + 1 for c in raw[:idx])
    return start, start + len(raw[idx])


def normalize_all_tables(blocks: list[dict]) -> None:
    """เติม b["table"] ให้ทุก table block โดยดู text block ก่อนหน้าเป็นบริบท
    ตารางที่ต่อจากตารางก่อนหน้าทันที (งบยาวข้ามหน้า) และหาชื่อไม่ได้ จะรับชื่อ/หน่วยต่อจากตารางก่อนหน้า"""
    context: list[str] = []
    prev_table = None
    note = ""  # หัวข้อ Note ล่าสุดที่ผ่านมา
    section = None
    for b in blocks:
        if b.get("section") != section:  # ขึ้น Item ใหม่ -> ล้าง Note เดิม
            section, note = b.get("section"), ""
        if b["type"] == "text":
            if NOTE_RE.match(b["text"]) and len(b["text"]) <= 150:
                note = b["text"]
            context.append(b["text"])
            if len(context) > 5:
                context.pop(0)
            continue
        t = normalize_table(b, context)
        if prev_table is not None and not context:
            if not t["title"]:
                t["title"], t["statement"] = prev_table["title"], prev_table["statement"]
            if not t["unit"]:
                t["unit"], t["scale"] = prev_table["unit"], prev_table["scale"]
                t["unit_source"] = prev_table["unit_source"]
        t["unit_label"] = unit_label(t["unit"], t["unit_source"], [c for r in t["raw_rows"] for c in r],
                                     [x for r in b["rows"] for c in r for x in c.get("ix", [])])
        t["note"] = note
        b["table"] = t
        prev_table = t
        context = []
