"""
chunker.py
ตัดเอกสารเป็น chunk 2 แบบ (schema เดียวกัน ต่างกันที่ metadata.strategy) ดู schemas/chunk.schema.json

  naive       : ต่อข้อความทั้ง section (ตารางเป็นข้อความดิบทีละแถว) แล้วตัดทุก 200 token ซ้อนกัน 30 token
  table_aware : ข้อความตัดตามย่อหน้า, ตารางตัดตามแถว (ไม่ตัดกลางแถว) และใส่หัวตารางซ้ำทุก chunk
                (บริษัท ปี ชื่องบ หน่วย หัวคอลัมน์) เขียนตารางได้ 5 รูปแบบ ดู TABLE_FORMATS

chunk = {"chunk_id": "msft-10k-fy2024::item_8::table::0003", "text": "...", "metadata": {...}}
metadata แบนทั้งหมด (str/int/float/bool) เพราะ ChromaDB ไม่รับ list หรือ None

ตำแหน่ง char_start / char_end ของทุก chunk อ้างถึง "clean text" ของทั้งเล่ม
(data/interim/clean_text/{doc_id}.txt) ซึ่งคือ block ทุกอันต่อกันด้วย "\\n\\n" (ตารางเป็นข้อความดิบ)
"""
import json
import re

from .tables import PLAIN_UNIT_RE, body_row_span, raw_table_text
from .tokenizer import content_tokens, count_tokens, count_tokens_batch, token_offsets

TABLE_FORMATS = ("markdown", "sentence", "json", "csv", "flat")
SPECIAL = 2  # [CLS] + [SEP]
TOTAL_RE = re.compile(r"^total\b", re.I)
YEAR_IN_TEXT_RE = re.compile(r"\b(20\d{2})\b")
BLOCK_SEP = "\n\n"


def chunk_set_name(strategy: str, fmt: str | None = None) -> str:
    """ชื่อชุด chunk ที่ใช้ทั้งชื่อไฟล์และชื่อ collection เช่น naive, table_aware_markdown"""
    return strategy if strategy == "naive" else f"{strategy}_{fmt}"


# ---------------------------------------------------------------------------
# clean text ของทั้งเล่ม
# ---------------------------------------------------------------------------
def block_text(b: dict) -> str:
    return b["text"] if b["type"] == "text" else raw_table_text(b["table"])


def build_clean_text(blocks: list[dict]) -> str:
    """ต่อทุก block เป็นข้อความเดียว และใส่ตำแหน่ง char_start/char_end ให้แต่ละ block"""
    parts, pos = [], 0
    for b in blocks:
        s = block_text(b)
        b["char_start"], b["char_end"] = pos, pos + len(s)
        parts.append(s)
        pos += len(s) + len(BLOCK_SEP)
    return BLOCK_SEP.join(parts)


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------
def flatten_meta(meta: dict) -> dict:
    """ตัดค่า None/ว่างทิ้ง และแปลงค่าให้เป็นชนิดที่ ChromaDB รับ"""
    out = {}
    for k, v in meta.items():
        if v is None or v == "":
            continue
        out[k] = v if isinstance(v, (bool, int, float, str)) else str(v)
    return out


def doc_meta(doc: dict) -> dict:
    """metadata ระดับเอกสาร ใส่ในทุก chunk ทั้งสองแบบ (ใช้กรองบริษัท/ปีได้เท่ากัน)"""
    keys = ["doc_id", "ticker", "company", "cik", "sector", "industry", "fiscal_year",
            "period_end", "filing_date", "accession", "form", "source_url"]
    out = {k: doc.get(k) for k in keys}
    out["filing_year"] = int(doc["filing_date"][:4]) if doc.get("filing_date") else None
    return out


def year_meta(years: list[int]) -> dict:
    """ปีงบที่ chunk มีข้อมูล -> flag แบน fy_2024: True และข้อความ fiscal_years: "2024,2023" """
    ys = sorted(set(years), reverse=True)
    return {"fiscal_years": ",".join(map(str, ys)), **{f"fy_{y}": True for y in ys}}


def years_in_text(text: str, fy: int) -> list[int]:
    """ปีงบที่เอ่ยถึงในข้อความ (เฉพาะช่วง fy-5 ถึง fy) ถ้าไม่มีเลยถือว่าเป็นปีของเล่มนั้น"""
    ys = [int(y) for y in YEAR_IN_TEXT_RE.findall(text) if fy - 5 <= int(y) <= fy]
    return ys or [fy]


# ---------------------------------------------------------------------------
# เครื่องมือตัดข้อความ
# ---------------------------------------------------------------------------
def window_split(text: str, window: int, overlap: int) -> list[tuple[int, int]]:
    """ตัดข้อความเป็นช่วง token ยาว window ซ้อนกัน overlap คืนช่วงตัวอักษร (start, end) ของข้อความเดิม"""
    offs = token_offsets(text)
    spans = []
    step = max(1, window - overlap)
    for s in range(0, len(offs), step):
        e = min(s + window, len(offs))
        spans.append((offs[s][0], offs[e - 1][1]))
        if e == len(offs):
            break
    return spans


SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(“\"$])")


def split_long_text(text: str, limit: int) -> list[tuple[int, int]]:
    """ย่อหน้าที่ยาวเกิน limit: ตัดตามประโยค, ประโยคเดียวยังยาวเกิน -> ตัดตาม token
    คืนช่วงตัวอักษร (start, end) ภายในย่อหน้า"""
    if content_tokens(text) <= limit:
        return [(0, len(text))]
    # ตำแหน่งของแต่ละประโยคในย่อหน้า
    sents, pos = [], 0
    for s in SENT_RE.split(text):
        a = text.index(s, pos)
        sents.append((a, a + len(s)))
        pos = a + len(s)
    parts: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    cur_n = 0
    for a, b in sents:
        n = content_tokens(text[a:b])
        if n > limit:
            if cur:
                parts.append(cur)
                cur, cur_n = None, 0
            parts.extend((a + x, a + y) for x, y in window_split(text[a:b], limit, 0))
            continue
        if cur and cur_n + n > limit:
            parts.append(cur)
            cur, cur_n = None, 0
        cur = (cur[0], b) if cur else (a, b)
        cur_n += n
    if cur:
        parts.append(cur)
    return parts


# ---------------------------------------------------------------------------
# การเขียนตารางลง chunk (5 รูปแบบ)
# ---------------------------------------------------------------------------
def table_context_line(doc: dict, t: dict, limit: int | None = None) -> str:
    """บรรทัดบริบทที่ใส่ซ้ำทุก chunk ของตาราง ถ้ายาวเกิน limit token ให้ตัดชื่อตาราง ไม่ตัดหน่วย"""
    parts = [f"{doc.get('company', '')} ({doc.get('ticker', '')}) Form 10-K fiscal year {doc.get('fiscal_year', '')}"]
    if t.get("note") and t["note"] != t["title"]:
        parts.append(t["note"])
    if t["title"]:
        parts.append(t["title"])
    line = " | ".join(parts)
    unit = f" | {t['unit_label']}" if t.get("unit_label") else ""
    if limit is not None:
        # หน่วยที่ยาวผิดปกติได้ที่ไม่เกินครึ่งหนึ่งของบรรทัด
        unit = truncate_tokens(unit, limit // 2)
        line = truncate_tokens(line, limit - content_tokens(unit))
    return line + unit


def _col_name(c: str) -> str:
    return f"fiscal {c}" if re.fullmatch(r"\d{4}", c) else c


def _csv(s: str) -> str:
    return '"' + s.replace('"', '""') + '"' if any(ch in s for ch in ',"\n') else s


def header_lines(t: dict, fmt: str) -> list[str]:
    cols = t["columns"]
    if fmt == "markdown":
        if not cols:
            return []
        return ["| Item | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    if fmt == "csv":
        return [",".join(["item"] + [_csv(c) for c in cols])] if cols else []
    if fmt == "flat":
        return [" ".join(t["header"])] if t["header"] else []
    if fmt == "sentence":
        return [f"Columns: {', '.join(_col_name(c) for c in cols)}."] if cols else []
    return []  # json: ชื่อคอลัมน์อยู่ในทุกแถวแล้ว


def _json_val(v: float | None, cell: str):
    if v is None:
        return cell
    return int(v) if float(v).is_integer() and "." not in cell else v


def unique_keys(cols: list[str]) -> list[str]:
    """ชื่อคอลัมน์ที่ซ้ำกันเติมลำดับ เช่น ["2024", "2024"] -> ["2024", "2024 (2)"]
    ไม่งั้นค่าใน JSON object เขียนทับกันแล้วตัวเลขหาย ("item" สงวนไว้ให้ชื่อแถว)"""
    out, used = [], {"item"}
    for c in cols:
        k, n = c, 2
        while k in used:
            k, n = f"{c} ({n})", n + 1
        used.add(k)
        out.append(k)
    return out


def render_row(row: dict, t: dict, fmt: str) -> str:
    label, cells, cols = row["label"], row["cells"], t["columns"]
    aligned = len(cells) == len(cols) and cols
    if fmt == "markdown":
        n = max(len(cols), len(cells))
        return "| " + " | ".join([label] + cells + [""] * (n - len(cells))) + " |"
    if fmt == "csv":
        return ",".join([_csv(label)] + [_csv(c) for c in cells])
    if fmt == "flat":
        return " ".join([label] + cells).strip()
    if fmt == "json":
        obj = {"item": label}
        if aligned:
            obj.update({k: _json_val(v, s) for k, v, s in zip(unique_keys(cols), row["values"], cells)})
        elif cells:
            obj["values"] = [_json_val(v, s) for v, s in zip(row["values"], cells)]
        return json.dumps(obj, ensure_ascii=False)
    if fmt == "sentence":
        if not cells:
            return f"{label.rstrip(': ')}:" if label else ""
        # ประโยคต้องอ่านรู้เรื่องในตัวเอง -> พ่วงหัวกลุ่ม เช่น "Cost of revenue - Product was ..."
        name = label or "Value"
        if row.get("group") and not TOTAL_RE.match(label):
            name = f"{row['group']} - {name}"
        if aligned:
            pairs = [f"{c} for {_col_name(k)}" for k, c in zip(cols, cells)]
            body = ", ".join(pairs[:-1]) + (" and " if len(pairs) > 1 else "") + pairs[-1]
        else:
            body = ", ".join(cells)
        return f"{name} was {body}."
    raise ValueError(f"ไม่รู้จักรูปแบบตาราง: {fmt}")


def truncate_tokens(text: str, n: int) -> str:
    """ตัดข้อความให้เหลือไม่เกิน n token (ไม่รวม [CLS]/[SEP])"""
    offs = token_offsets(text)
    return text if len(offs) <= n else text[:offs[n - 1][1]]


def table_head(doc: dict, t: dict, fmt: str, limit: int) -> list[str]:
    """หัวตารางที่ใส่ซ้ำทุก chunk; ตารางกว้างมาก (เช่นงบส่วนของผู้ถือหุ้น) หัวอาจยาวเกินครึ่งของ limit
    -> ตัดหัวคอลัมน์ให้สั้นลง เพื่อให้ยังมีที่ใส่แถวข้อมูล"""
    ctx = table_context_line(doc, t, limit // 4)
    cols = header_lines(t, fmt)
    budget = limit // 2 - content_tokens(ctx)
    if sum(content_tokens(h) for h in cols) > budget:
        cols = [truncate_tokens(" ".join(cols), max(budget, 0))] if budget > 8 else []
    return [ctx] + [c for c in cols if c]


def table_chunks(doc: dict, t: dict, fmt: str, limit: int) -> list[tuple[str, list[int]]]:
    """ตัดตารางเป็นหลาย chunk ตามแถว ใส่หัวตารางซ้ำทุกชิ้น คืน [(ข้อความ, [index แถวที่อยู่ใน chunk])]
    แถวหัวกลุ่ม (มีแต่ชื่อ เช่น "Revenue:") ติดไปกับแถวลูก และใส่ซ้ำเมื่อกลุ่มถูกตัดข้าม chunk
    ทุก chunk ที่คืนไปนับ token จริงแล้วว่าไม่เกิน limit"""
    chunks = _pack_rows(doc, t, fmt, limit)
    out = []
    head = table_head(doc, t, fmt, limit)
    for text, idxs in chunks:
        out.extend(_enforce_limit(text, idxs, head, limit))
    return out


def _enforce_limit(text: str, idxs: list[int], head: list[str], limit: int) -> list[tuple[str, list[int]]]:
    """ตรวจด้วยการนับ token จริง ถ้าเกิน limit แบ่งแถวครึ่งหนึ่งแล้วตรวจซ้ำ (การนับแบบบวกสะสมอาจคลาดได้เล็กน้อย)"""
    if count_tokens(text) <= limit:
        return [(text, idxs)]
    body = text.split("\n")[len(head):]
    if len(body) <= 1:
        room = max(8, limit - SPECIAL - sum(content_tokens(h) for h in head) - 4)
        line = body[0] if body else ""
        return [("\n".join(head + [line[a:b]]), idxs) for a, b in window_split(line, room, 0)]
    mid = len(body) // 2
    # แถวใน chunk อาจมีหัวกลุ่มที่ใส่ซ้ำ ทำให้ body ยาวกว่า idxs ได้ 1 แถว -> แบ่ง idxs ตามสัดส่วน
    cut = max(1, min(len(idxs) - 1, round(len(idxs) * mid / len(body)))) if len(idxs) > 1 else 1
    left = _enforce_limit("\n".join(head + body[:mid]), idxs[:cut], head, limit)
    right = _enforce_limit("\n".join(head + body[mid:]), idxs[cut:] or idxs[-1:], head, limit)
    return left + right


def _pack_rows(doc: dict, t: dict, fmt: str, limit: int) -> list[tuple[str, list[int]]]:
    head = table_head(doc, t, fmt, limit)
    head_n = sum(content_tokens(h) for h in head)
    # (บรรทัด, เป็นหัวกลุ่มไหม, จำนวน token, index แถว)
    rows = []
    for i, r in enumerate(t["rows"]):
        line = render_row(r, t, fmt)
        if line:
            rows.append((line, not r["cells"], content_tokens(line), i, TOTAL_RE.match(r["label"]) is not None))

    chunks: list[list[tuple]] = []
    cur: list[tuple] = []
    group = None  # แถวหัวกลุ่มล่าสุด

    def total(items):
        return SPECIAL + head_n + sum(x[2] for x in items)

    for item in rows:
        line, is_group, n, idx, is_total = item
        if SPECIAL + head_n + n > limit:
            # แถวเดียวยาวเกิน (ตารางกว้างมาก) -> ตัดตาม token เป็นทางเลือกสุดท้าย
            if cur:
                chunks.append(cur)
                cur = []
            room = max(16, limit - SPECIAL - head_n)
            for a, b in window_split(line, room, 0):
                chunks.append([(line[a:b], False, 0, idx, False)])
            continue
        if cur and total(cur + [item]) > limit:
            carry = [cur.pop()] if cur[-1][1] else []  # อย่าให้หัวกลุ่มค้างท้าย chunk
            if cur:
                chunks.append(cur)
            cur = carry
            if not carry and not is_group and group is not None:
                cur = [group]
        cur.append(item)
        if is_group:
            group = item
        elif is_total:
            group = None  # แถว "Total ..." ปิดกลุ่ม ไม่ต้องใส่หัวกลุ่มซ้ำให้แถวหลังจากนี้
    if cur:  # รวมชิ้นท้ายที่มีแต่ข้อความ (เช่นย่อหน้าของผู้สอบบัญชีในตาราง) ไม่งั้นเนื้อหาหาย
        chunks.append(cur)
    # index แถวนับเฉพาะแถวข้อมูล: หัวกลุ่มที่ใส่ซ้ำไม่นับ ไม่งั้น row_start จะชี้ไปแถวที่อยู่ใน chunk ก่อนหน้า
    return [("\n".join(head + [x[0] for x in c]), [x[3] for x in c if not x[1]] or [x[3] for x in c])
            for c in chunks]


# ---------------------------------------------------------------------------
# chunk ทั้ง section
# ---------------------------------------------------------------------------
def naive_chunks(doc: dict, clean_text: str, blocks: list[dict], section: dict, cfg: dict) -> list[dict]:
    """blocks ต้องผ่าน build_clean_text แล้ว (มี char_start/char_end)"""
    sec_start, sec_end = blocks[0]["char_start"], blocks[-1]["char_end"]
    text = clean_text[sec_start:sec_end]
    base = doc_meta(doc)
    fy = int(doc["fiscal_year"])
    out = []
    for i, (a, e) in enumerate(window_split(text, cfg["window"], cfg["overlap"])):
        a, e = a + sec_start, e + sec_start
        first = next((b for b in reversed(blocks) if b["char_start"] <= a), blocks[0])
        last = next((b for b in reversed(blocks) if b["char_start"] < e), first)
        piece = clean_text[a:e]
        meta = {**base, "chunk_set": "naive", "strategy": "naive", "section": section["key"],
                "section_title": section["title"], "block_type": "mixed", "chunk_index": i,
                "page": first.get("page"), "block_start": first["idx"], "block_end": last["idx"],
                "char_start": a, "char_end": e, **year_meta(years_in_text(piece, fy))}
        out.append({"chunk_id": f"{doc['doc_id']}::{section['key']}::naive::{i:04d}",
                    "text": piece, "metadata": meta})
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def covered_by_table(lines: list[str], head: str, section: dict) -> bool:
    """ข้อความสั้นก่อนตารางซ้ำกับสิ่งที่มีอยู่แล้วทุกบรรทัดหรือไม่:
    อยู่ในหัวตาราง (ชื่องบ/Note), เป็นบรรทัดหน่วยล้วน "(In millions)" หรือเป็นหัวข้อ Item (อยู่ใน metadata section_title)"""
    h, sec = _norm(head), _norm(section["title"])
    for line in lines:
        s = _norm(line)
        is_item = s.startswith("item") and sec and s.endswith(sec)
        if not (s in h or PLAIN_UNIT_RE.fullmatch(s) or is_item):
            return False
    return True


def table_aware_chunks(doc: dict, blocks: list[dict], section: dict, cfg: dict, fmt: str) -> list[dict]:
    text_limit = cfg["text_max_tokens"]
    table_limit = cfg["table_max_tokens"]
    base = doc_meta(doc)
    fy = int(doc["fiscal_year"])
    cset = chunk_set_name("table_aware", fmt)
    prefix = (f"{doc.get('company')} ({doc.get('ticker')}) 10-K FY{doc.get('fiscal_year')} "
              f"{section['key'].replace('_', ' ').title()}: ") if cfg.get("text_prefix") else ""
    out: list[dict] = []
    counters = {"text": 0, "table": 0}

    def emit(kind: str, text: str, first: dict, last: dict, char_span: tuple[int, int], extra: dict):
        i = counters[kind]
        counters[kind] += 1
        meta = {**base, "chunk_set": cset, "strategy": "table_aware", "section": section["key"],
                "section_title": section["title"], "block_type": kind, "chunk_index": len(out),
                "page": first.get("page"), "block_start": first["idx"], "block_end": last["idx"],
                "char_start": char_span[0], "char_end": char_span[1], **extra}
        out.append({"chunk_id": f"{doc['doc_id']}::{section['key']}::{kind}::{i:04d}",
                    "text": text, "metadata": meta})

    # รวมย่อหน้าติดกันให้เต็ม text_limit โดยไม่ตัดกลางย่อหน้า
    pend: list[tuple[str, dict, int, int]] = []  # (ข้อความ, block, char_start, char_end)
    pend_n = 0
    budget = text_limit - (content_tokens(prefix) if prefix else 0)
    short = cfg.get("short_text_max_tokens", 0) - SPECIAL  # ก้อนข้อความที่สั้นไม่เกินนี้ถือว่าเป็นหัวข้อลอย

    def flush_text():
        nonlocal pend, pend_n
        if pend:
            body = "\n".join(p[0] for p in pend)
            emit("text", prefix + body, pend[0][1], pend[-1][1], (pend[0][2], pend[-1][3]),
                 year_meta(years_in_text(body, fy)))
        pend, pend_n = [], 0

    for b in blocks:
        if b["type"] == "text":
            # มีแค่หัวข้อสั้น ๆ รออยู่ และย่อหน้านี้ยาวจนรวมไม่ได้ -> แบ่งย่อหน้าให้มีที่สำหรับหัวข้อ ไม่ปล่อยหัวข้อลอย
            room = budget
            if pend and pend_n <= short and pend_n + content_tokens(b["text"]) > budget:
                room = budget - pend_n
            for a, e in split_long_text(b["text"], room):
                piece = b["text"][a:e].strip()
                if not piece:
                    continue
                n = content_tokens(piece)
                if pend and pend_n + n > budget:
                    flush_text()
                pend.append((piece, b, b["char_start"] + a, b["char_start"] + e))
                pend_n += n
            continue
        t = b["table"]
        pieces = table_chunks(doc, t, fmt, table_limit)
        # ชื่องบ/หน่วยสั้น ๆ ที่ซ้ำกับหัวตารางถัดไปทั้งหมด -> ไม่ต้องมี chunk ของตัวเอง
        if (pieces and pend and pend_n <= short
                and covered_by_table([p[0] for p in pend], table_head(doc, t, fmt, table_limit)[0], section)):
            pend, pend_n = [], 0
        flush_text()
        extra = {"statement": t["statement"], "statement_title": t["title"], "note": t.get("note"),
                 "unit": t["unit"], "table_format": fmt, "n_rows": len(t["rows"])}
        for text, idxs in pieces:
            lo, hi = min(idxs), max(idxs)
            span = (b["char_start"] + body_row_span(t, lo)[0], b["char_start"] + body_row_span(t, hi)[1])
            years = t["years"] or years_in_text(text, fy)
            emit("table", text, b, b, span, {**extra, "row_start": lo, "row_end": hi, **year_meta(years)})
    flush_text()
    return out


def finalize(chunks: list[dict]) -> list[dict]:
    """นับ token จริงของแต่ละ chunk ใส่ใน metadata และทำ metadata ให้แบน"""
    for c in chunks:
        c["metadata"]["n_tokens"] = count_tokens(c["text"])
        c["metadata"] = flatten_meta(c["metadata"])
    return chunks
