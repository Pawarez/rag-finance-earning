"""
sections.py
แบ่งเอกสาร 10-K ออกเป็น Item (item_1, item_1a, ..., item_16) โดยข้ามสารบัญ

หลักการ
  - หัวข้อ Item คือ text block สั้น ๆ ที่ขึ้นต้นด้วย "Item 7." / "ITEM 1A." (อาจมี "PART II" นำหน้า)
  - Item เดียวกันอาจเจอหลายครั้ง (สารบัญ, ประโยคอ้างอิง) ให้เลือกครั้งที่ "มีเนื้อหาตามหลังยาวที่สุด"
    เพราะรายการในสารบัญจะอยู่ติดกับหัวข้อถัดไปเสมอ
  - สุดท้ายเรียงตามลำดับ Item ที่ถูกต้อง (1 < 1A < 2 < ... < 16) ตัดตัวที่ลำดับผิดทิ้ง
"""
import re

ITEM_RE = re.compile(
    r"^(?:part\s+[ivx]+\W*)?item\s*(\d{1,2})([a-c])?(?![a-z0-9])\s*[.:\-–—]?\s*(.*)$", re.I)
HEADING_MAX_LEN = 200


def item_order(key: str) -> tuple[int, str]:
    m = re.match(r"item_(\d+)([a-c]?)", key)
    return (int(m[1]), m[2]) if m else (999, "")


def find_candidates(blocks: list[dict]) -> list[dict]:
    """หา text block ทุกอันที่หน้าตาเหมือนหัวข้อ Item"""
    cands = []
    for pos, b in enumerate(blocks):
        if b["type"] != "text" or len(b["text"]) > HEADING_MAX_LEN:
            continue
        m = ITEM_RE.match(b["text"])
        if not m or not (1 <= int(m[1]) <= 16):
            continue
        title = m[3].strip()
        # ประโยคอ้างอิง เช่น "Item 8 of this report ..." (ชื่อหัวข้อจริงไม่ขึ้นต้นด้วยตัวพิมพ์เล็ก)
        if title[:1].islower():
            continue
        cands.append({"key": f"item_{int(m[1])}{(m[2] or '').lower()}", "pos": pos, "title": title})
    return cands


def _longest_ordered(chosen: list[dict]) -> list[dict]:
    """เลือกชุดหัวข้อที่ยาวที่สุดซึ่งลำดับในเอกสารตรงกับลำดับ Item (longest increasing subsequence)"""
    n = len(chosen)
    best = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if item_order(chosen[j]["key"]) < item_order(chosen[i]["key"]) and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    if not n:
        return []
    i = max(range(n), key=lambda k: best[k])
    out = []
    while i != -1:
        out.append(chosen[i])
        i = prev[i]
    return out[::-1]


def find_override(blocks: list[dict], rule: dict) -> tuple[int, int] | None:
    """หาช่วง section จากหัวข้อเริ่ม/จบที่กำหนดใน config (ใช้กับบริษัทที่ไม่มีหัวข้อ Item ในเนื้อหา)
    ถ้าหัวข้อเริ่มเจอหลายครั้ง (เช่นในสารบัญ) เลือกครั้งที่มีตารางระหว่างเริ่ม-จบมากที่สุด"""
    start_rx, end_rx = re.compile(rule["start"], re.I), re.compile(rule["end"], re.I)
    best = None
    for i, b in enumerate(blocks):
        if b["type"] != "text" or not start_rx.search(b["text"]):
            continue
        end = next((j for j in range(i + 1, len(blocks))
                    if blocks[j]["type"] == "text" and end_rx.search(blocks[j]["text"])), len(blocks))
        n_tables = sum(1 for b2 in blocks[i:end] if b2["type"] == "table")
        if best is None or n_tables > best[2]:
            best = (i, end, n_tables)
    return best[:2] if best else None


def split_sections(blocks: list[dict], overrides: dict | None = None) -> list[dict]:
    """คืนรายการ section: {"key", "title", "start", "end"} (end ไม่รวม) และใส่ b["section"] ให้ทุก block
    overrides = {item_key: {start: regex, end: regex}} สำหรับบริษัทที่ไม่มีหัวข้อ Item (เช่น Intel)"""
    cands = find_candidates(blocks)
    overrides = overrides or {}
    cands = [c for c in cands if c["key"] not in overrides]
    # ความยาวสะสมของข้อความ ใช้วัดว่าหลังหัวข้อแต่ละอันมีเนื้อหายาวแค่ไหน
    cum = [0]
    for b in blocks:
        size = len(b["text"]) if b["type"] == "text" else sum(len(c["text"]) for r in b["rows"] for c in r)
        cum.append(cum[-1] + size)

    best: dict[str, dict] = {}
    for k, c in enumerate(cands):
        nxt = cands[k + 1]["pos"] if k + 1 < len(cands) else len(blocks)
        c["span"] = cum[nxt] - cum[c["pos"] + 1]
        if c["key"] not in best or c["span"] > best[c["key"]]["span"]:
            best[c["key"]] = c

    chosen = _longest_ordered(sorted(best.values(), key=lambda c: c["pos"]))
    # section ที่กำหนดเอง: มีจุดจบชัดเจน (end) ไม่ต้องรอหัวข้อถัดไป
    fixed = []
    for key, rule in overrides.items():
        span = find_override(blocks, rule)
        if span:
            fixed.append({"key": key, "pos": span[0], "end": span[1], "title": blocks[span[0]]["text"][:HEADING_MAX_LEN]})
    chosen = sorted(chosen + fixed, key=lambda c: c["pos"])
    sections = []
    if chosen and chosen[0]["pos"] > 0:
        sections.append({"key": "cover", "title": "Cover and table of contents", "start": 0,
                         "end": chosen[0]["pos"]})
    for k, c in enumerate(chosen):
        end = chosen[k + 1]["pos"] if k + 1 < len(chosen) else len(blocks)
        if "end" in c:
            end = min(end, c["end"])
        title = c["title"]
        # บางเล่มแยก "Item 7." กับชื่อหัวข้อไว้คนละบรรทัด -> ใช้บรรทัดถัดไปเป็นชื่อ
        if not title and c["pos"] + 1 < end and blocks[c["pos"] + 1]["type"] == "text":
            title = blocks[c["pos"] + 1]["text"][:HEADING_MAX_LEN]
        sections.append({"key": c["key"], "title": title, "start": c["pos"], "end": end})
    if not sections:
        sections.append({"key": "full", "title": "", "start": 0, "end": len(blocks)})

    for b in blocks:
        b["section"] = "unmapped"  # block ที่ไม่อยู่ใน section ใด (เช่น หลัง section ที่กำหนดจุดจบเอง)
    for s in sections:
        s["n_blocks"] = s["end"] - s["start"]
        s["n_tables"] = sum(1 for b in blocks[s["start"]:s["end"]] if b["type"] == "table")
        for b in blocks[s["start"]:s["end"]]:
            b["section"] = s["key"]
    return sections


def section_blocks(blocks: list[dict], section: dict, sec_cfg: dict) -> list[dict]:
    """block ของ section โดยตัดท้ายทิ้งตั้งแต่บรรทัดที่ตรง stop_patterns ใน config"""
    out = blocks[section["start"]:section["end"]]
    pat = (sec_cfg.get("stop_patterns") or {}).get(section["key"])
    if pat:
        rx = re.compile(pat, re.I)
        for i, b in enumerate(out):
            if b["type"] == "text" and i > 0 and rx.search(b["text"]):
                return out[:i]
    return out


def select_sections(sections: list[dict], sec_cfg: dict) -> list[str]:
    """เลือก section ตาม config: include + fallback (เช่น Item 8 ของ NVIDIA ไม่มีงบ -> ใช้ Item 15)"""
    by_key = {s["key"]: s for s in sections}
    picked: list[str] = []
    for key in sec_cfg.get("include", ["item_8"]):
        s = by_key.get(key)
        if s:
            picked.append(key)
        fb = (sec_cfg.get("fallback") or {}).get(key)
        if fb and (s is None or s["n_tables"] < fb.get("min_tables", 1)) and fb["use"] in by_key:
            picked.append(fb["use"])
    # คงลำดับตามเอกสาร และไม่ซ้ำ
    order = {s["key"]: i for i, s in enumerate(sections)}
    return sorted(set(picked), key=lambda k: order[k])
