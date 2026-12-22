"""
parse_html.py
แปลงไฟล์ 10-K (HTML ที่ฝัง inline XBRL) ให้เป็นลำดับ block ตามลำดับในเอกสาร

block มี 3 ชนิด
  {"type": "text",  "text": "...", "page": 12}
  {"type": "table", "rows": [[{"text": "...", "colspan": 1}, ...], ...], "page": 12}
  {"type": "page_break", "page": 13}
"""
import re

from bs4 import BeautifulSoup, Comment, Doctype, NavigableString, Tag

# แท็กที่ถือว่าเป็น "กล่อง" ขึ้นบรรทัดใหม่ (ข้อความในแท็กอื่น เช่น span, b, ix:nonfraction ถือว่าอยู่ในบรรทัดเดียวกัน)
BLOCK_TAGS = {"p", "div", "table", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol",
              "section", "article", "center", "blockquote", "hr", "body", "html"}

_WS = re.compile(r"\s+")


def norm_text(s: str) -> str:
    """ทำความสะอาดช่องว่าง: non-breaking space / zero-width -> ช่องว่างปกติ แล้วยุบให้เหลือช่องเดียว"""
    s = s.replace("\xa0", " ").replace("\u200b", "").replace("\u2009", " ")
    return _WS.sub(" ", s).strip()


def _style(el: Tag) -> str:
    return (el.get("style") or "").lower().replace(" ", "")


def _is_hidden(el: Tag) -> bool:
    return "display:none" in _style(el)


def _int(v, default=1) -> int:
    try:
        return max(1, int(str(v).strip()))
    except (TypeError, ValueError):
        return default


def unit_kind(ref: str | None) -> str:
    """ชนิดหน่วยจาก unitRef ของแท็ก XBRL (แต่ละบริษัทตั้งชื่อต่างกัน เช่น usd, U_USD, usdPerShare)
    คืน usd / usd_per_share / shares / other (เช่น เปอร์เซ็นต์ จำนวนปี)"""
    r = (ref or "").lower()
    if "usd" in r and "share" in r:
        return "usd_per_share"
    if re.fullmatch(r"(u_|iso4217_)?usd", r):
        return "usd"
    if re.fullmatch(r"(u_)?(xbrli_?)?shares?", r):
        return "shares"
    return "other"


def row_ix(tr: Tag) -> dict[int, list[dict]]:
    """แท็กตัวเลข inline XBRL ของแต่ละช่องในแถว: ลำดับ <td> -> [แท็ก]
    paren = ก่อนตัวเลขพิมพ์วงเล็บเปิดไว้หรือไม่ (อ่านจาก HTML ตรง ๆ ใช้ตรวจเครื่องหมายแยกจาก parse_number)"""
    out: dict[int, list[dict]] = {}
    before = ""  # ข้อความทั้งหมดในแถวที่อยู่ก่อนตำแหน่งปัจจุบัน
    for i, td in enumerate(tr.find_all(["td", "th"], recursive=False)):
        for node in td.descendants:
            if isinstance(node, NavigableString):
                before += str(node)
            elif isinstance(node, Tag) and node.name.endswith("nonfraction"):
                out.setdefault(i, []).append({
                    "concept": node.get("name"), "context": node.get("contextref"),
                    "unit": unit_kind(node.get("unitref")), "scale": int(node.get("scale") or 0),
                    "sign": node.get("sign") or "", "text": norm_text(node.get_text("")),
                    "paren": before.replace("$", "").rstrip().endswith("(")})
    return out


def parse_html(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")

    # 1) ลบส่วนที่ไม่ใช่เนื้อหา: script/style, ส่วนหัว XBRL ที่ซ่อนไว้ (ix:header), และ element ที่ display:none
    for t in soup(["script", "style", "head", "title"]):
        t.decompose()
    for t in soup.find_all(lambda x: x.name and (x.name == "ix:header" or x.name.endswith(":header"))):
        t.decompose()
    for t in soup.find_all(lambda x: isinstance(x, Tag) and x.attrs is not None and _is_hidden(x)):
        t.decompose()
    # <br> -> ช่องว่าง เพื่อไม่ให้คำติดกัน เช่น "Year Ended<br>June 30" -> "Year Ended June 30"
    for br in soup.find_all("br"):
        br.replace_with(" ")

    # 2) ทำเครื่องหมาย element ที่ "ข้างในมีกล่อง" (เช่น ix:nonnumeric ที่ครอบหลายย่อหน้า)
    #    element แบบนี้ต้องเดินเข้าไปข้างใน ไม่ใช่ดึงข้อความทั้งก้อนเป็นบรรทัดเดียว
    has_block: set[int] = set()
    for el in soup.find_all(list(BLOCK_TAGS)):
        for p in el.parents:
            if id(p) in has_block:
                break
            has_block.add(id(p))

    blocks: list[dict] = []
    buf: list[str] = []
    page = 1

    def flush():
        # ข้อความ inline ที่สะสมไว้ -> 1 text block
        text = norm_text("".join(buf))
        buf.clear()
        if text:
            blocks.append({"type": "text", "text": text, "page": page})

    def page_break():
        nonlocal page
        flush()
        # ไม่ใส่ page_break ติดกันสองอัน
        if blocks and blocks[-1]["type"] == "page_break":
            return
        page += 1
        blocks.append({"type": "page_break", "page": page})

    def emit_table(tbl: Tag):
        rows = []
        for tr in tbl.find_all("tr"):
            if tr.find_parent("table") is not tbl:  # ข้ามแถวของตารางซ้อน
                continue
            cells = [{"text": norm_text(td.get_text("")), "colspan": _int(td.get("colspan"))}
                     for td in tr.find_all(["td", "th"], recursive=False)]
            for i, tags in row_ix(tr).items():
                cells[i]["ix"] = tags
            if any(c["text"] for c in cells):
                rows.append(cells)
        if not rows:
            return
        # scale ของตัวเลขที่ติดแท็ก inline XBRL ในตาราง (6 = หลักล้าน) ใช้หาหน่วยเมื่อไม่มีบรรทัด "(in millions)"
        ix_scales: dict[str, int] = {}
        for ix in tbl.find_all(lambda x: x.name and x.name.endswith("nonfraction")):
            if unit_kind(ix.get("unitref")) == "usd":
                k = str(ix.get("scale") or "0")
                ix_scales[k] = ix_scales.get(k, 0) + 1
        if len(rows) == 1:
            # ตาราง 1 แถว มักเป็นการจัดหน้า (หัวข้อ, เชิงอรรถ) -> ถือเป็นข้อความ
            text = norm_text(" ".join(c["text"] for c in rows[0] if c["text"]))
            blocks.append({"type": "text", "text": text, "page": page})
        else:
            blocks.append({"type": "table", "rows": rows, "page": page, "ix_scales": ix_scales})

    def walk(el: Tag):
        for ch in el.children:
            if isinstance(ch, (Comment, Doctype)):
                continue
            if isinstance(ch, NavigableString):
                buf.append(str(ch))
                continue
            if not isinstance(ch, Tag):
                continue
            if ch.name == "table":
                flush()
                emit_table(ch)
                continue
            if ch.name == "hr":
                page_break()
                continue
            st = _style(ch)
            if ch.name in BLOCK_TAGS or id(ch) in has_block:
                flush()
                if "page-break-before:always" in st or "break-before:page" in st:
                    page_break()
                walk(ch)
                flush()
                if "page-break-after:always" in st or "break-after:page" in st:
                    page_break()
            else:
                # element inline ล้วน (span, a, b, ix:nonfraction ...) -> ต่อข้อความเข้าบรรทัดปัจจุบัน
                buf.append(ch.get_text(""))

    walk(soup.body or soup)
    flush()
    return blocks
