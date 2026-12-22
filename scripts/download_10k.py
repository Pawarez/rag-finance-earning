"""
download_10k.py
ดาวน์โหลดรายงาน 10-K (ไฟล์ HTML ที่ฝัง inline XBRL) และข้อมูลตัวเลข XBRL (companyfacts)
จาก SEC EDGAR แบบอัตโนมัติ

ผู้จัดทำ: Chawalwit Pornsipak (ชวัลวิทย์ พรสี่ภาค)

ไม่ต้องสมัครหรือขอ API key แต่ SEC มีกติกา 2 ข้อ
  1. ทุก request ต้องมี header "User-Agent" ที่บอกชื่อและอีเมลผู้ใช้ (ไม่ใส่จะโดน 403)
  2. ยิงได้ไม่เกิน 10 requests ต่อวินาที (สคริปต์นี้หน่วงเวลาให้อัตโนมัติ)

ตั้งค่า User-Agent ครั้งเดียวผ่าน environment variable SEC_USER_AGENT
(ไม่ใส่อีเมลไว้ในโค้ด เพื่อไม่ให้อีเมลหลุดขึ้น GitHub)
    Windows PowerShell:  $env:SEC_USER_AGENT = "ชื่อภาษาอังกฤษ อีเมล"
    หรือส่งตอนรัน:        --user-agent "ชื่อภาษาอังกฤษ อีเมล"

วิธีใช้:
    pip install requests
    python scripts/download_10k.py --tickers MSFT NVDA --years 3
    python scripts/download_10k.py --years 3      # ไม่ใส่ --tickers = ทุกบริษัทใน data/catalog/companies.csv

ผลลัพธ์ที่ได้:
    data/raw/{TICKER}/FY{ปี}/{ชื่อไฟล์}.htm   -> ไฟล์ 10-K ต้นฉบับ (ห้ามแก้ไข)
    data/raw_xbrl/{TICKER}.json              -> ตัวเลขงบการเงินจาก XBRL ใช้ทำเฉลยตอนวัดผล
    data/catalog/manifest.jsonl              -> ทะเบียนเอกสาร 1 บรรทัดต่อ 1 เล่ม
"""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# ค่าคงที่: URL ของ API ฟรีจาก SEC
# ---------------------------------------------------------------------------
# ตาราง ticker -> CIK (CIK คือเลขประจำตัวบริษัทใน EDGAR)
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
# รายการเอกสารทั้งหมดที่บริษัทยื่นต่อ SEC (10-K, 10-Q, 8-K ฯลฯ)
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
# หน้าประวัติเอกสารเก่า (ชื่อไฟล์ได้จาก filings["files"] ของ SUBMISSIONS_URL)
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
# ตัวเลขงบการเงินทุกตัวที่บริษัทเคยรายงานในรูป XBRL
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
# ที่อยู่ไฟล์เอกสารจริงใน archive ของ EDGAR
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc}"


class Sec:
    """ตัวช่วยส่ง request ไปที่ SEC: ใส่ User-Agent ให้ทุกครั้ง และหน่วงเวลาไม่ให้เกิน rate limit"""

    def __init__(self, user_agent: str):
        # ใช้ Session เดียวตลอด เพื่อใช้การเชื่อมต่อซ้ำและใส่ header ครั้งเดียว
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.last = 0.0  # เวลาที่ส่ง request ครั้งล่าสุด

    def get(self, url: str) -> requests.Response:
        # เว้นอย่างน้อย 0.15 วินาทีต่อ request (~6-7 ครั้ง/วินาที ต่ำกว่าเพดาน 10 ครั้ง)
        wait = 0.15 - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        r = self.s.get(url, timeout=60)
        self.last = time.time()
        r.raise_for_status()  # ถ้า SEC ตอบ error (เช่น 403, 404) ให้หยุดและแจ้งทันที
        return r


def ticker_to_cik(sec: Sec) -> dict:
    """โหลดตาราง ticker -> CIK แล้วเติม 0 ข้างหน้าให้ครบ 10 หลักตามรูปแบบของ API"""
    data = sec.get(TICKER_MAP_URL).json()
    return {row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in data.values()}


def list_10k(sec: Sec, cik: str, n_years: int) -> list[dict]:
    """หา 10-K ล่าสุดจำนวน n_years เล่มของบริษัท (เรียงจากใหม่ไปเก่า)"""
    sub = sec.get(SUBMISSIONS_URL.format(cik=cik)).json()
    # "recent" เก็บเอกสารล่าสุดแค่ ~1,000 รายการ บริษัทที่ยื่นเอกสารถี่ (เช่น Meta ยื่น Form 4 เยอะ)
    # 10-K ปีเก่าจะหลุดไปอยู่ในไฟล์ประวัติ filings["files"] ต้องอ่านต่อจนได้ครบ
    pages = [sub["filings"]["recent"]]
    older = [f["name"] for f in sub["filings"].get("files", [])]
    out = []
    while pages:
        page = pages.pop(0)
        # ข้อมูลเก็บแบบแยกคอลัมน์: form[i], accessionNumber[i], ... คือเอกสารลำดับที่ i
        for i, form in enumerate(page["form"]):
            # เอาเฉพาะ 10-K ฉบับปกติ ข้าม 10-K/A (ฉบับแก้ไข) เพื่อไม่ให้ปีซ้ำ
            if form != "10-K":
                continue
            out.append({
                "company": sub["name"],
                "cik": cik,
                "accession": page["accessionNumber"][i],         # เลขอ้างอิงของการยื่นเอกสาร
                "filing_date": page["filingDate"][i],            # วันที่ยื่นต่อ SEC
                "period_end": page["reportDate"][i],             # วันสิ้นปีบัญชี
                "primary_document": page["primaryDocument"][i],  # ชื่อไฟล์ HTML หลักของ 10-K
            })
            if len(out) == n_years:
                return out
        if not pages and older:
            pages.append(sec.get(SUBMISSIONS_PAGE_URL.format(name=older.pop(0))).json())
    return out


def main():
    # -----------------------------------------------------------------------
    # 1) อ่าน argument จาก command line
    # -----------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="ดาวน์โหลด 10-K และ XBRL จาก SEC EDGAR")
    ap.add_argument("--tickers", nargs="+",
                    help="ticker ของบริษัท เช่น MSFT NVDA (ไม่ใส่ = ทุกบริษัทใน data/catalog/companies.csv)")
    ap.add_argument("--years", type=int, default=3, help="จำนวนปีย้อนหลังที่ต้องการ (ค่าเริ่มต้น 3)")
    ap.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT"),
                    help='ชื่อและอีเมล (ถ้าไม่ใส่จะอ่านจาก environment variable SEC_USER_AGENT)')
    ap.add_argument("--out", default="data", help="โฟลเดอร์ปลายทาง (ค่าเริ่มต้น data)")
    args = ap.parse_args()
    if not args.user_agent:
        ap.error("ต้องตั้ง SEC_USER_AGENT หรือใส่ --user-agent \"ชื่อ อีเมล\" ก่อน (กติกาของ SEC)")
    if not args.tickers:
        # อ่านรายชื่อบริษัททั้งหมดจากทะเบียนบริษัท
        with open(Path(args.out) / "catalog" / "companies.csv", encoding="utf-8") as f:
            args.tickers = [row["ticker"] for row in csv.DictReader(f)]

    # -----------------------------------------------------------------------
    # 2) เตรียมโฟลเดอร์ และอ่าน manifest เดิม (ถ้ามี) เพื่อข้ามเล่มที่เคยโหลดแล้ว
    # -----------------------------------------------------------------------
    sec = Sec(args.user_agent)
    root = Path(args.out)
    (root / "catalog").mkdir(parents=True, exist_ok=True)
    (root / "raw_xbrl").mkdir(parents=True, exist_ok=True)
    manifest_path = root / "catalog" / "manifest.jsonl"
    seen = set()
    if manifest_path.exists():
        seen = {json.loads(l)["doc_id"] for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    # -----------------------------------------------------------------------
    # 3) วนทีละบริษัท: แปลง ticker เป็น CIK -> โหลด XBRL -> โหลด 10-K ทีละปี
    # -----------------------------------------------------------------------
    ciks = ticker_to_cik(sec)
    for ticker in (t.upper() for t in args.tickers):
        cik = ciks.get(ticker)
        if not cik:
            print(f"[ข้าม] {ticker}: ไม่พบ ticker นี้ใน SEC")
            continue

        # 3.1 โหลดตัวเลข XBRL ทั้งหมดของบริษัท (โหลดใหม่ทุกครั้งเพื่อให้ได้ข้อมูลล่าสุด)
        facts_path = root / "raw_xbrl" / f"{ticker}.json"
        facts_path.write_bytes(sec.get(COMPANYFACTS_URL.format(cik=cik)).content)
        print(f"[xbrl] {ticker} -> {facts_path}")

        # 3.2 โหลด 10-K ทีละเล่ม
        for f in list_10k(sec, cik, args.years):
            # ปีงบ = ปีของวันสิ้นปีบัญชี เช่น NVIDIA สิ้นสุด ม.ค. 2025 -> FY2025
            fy = int(f["period_end"][:4])
            doc_id = f"{ticker.lower()}-10k-fy{fy}"  # รหัสเอกสาร เช่น msft-10k-fy2026
            if doc_id in seen:
                print(f"[มีแล้ว] {doc_id}")
                continue

            # ประกอบ URL ของไฟล์ (เลข accession ใน URL ต้องตัดขีดออก)
            url = ARCHIVE_URL.format(cik_int=int(cik), acc_nodash=f["accession"].replace("-", ""),
                                     doc=f["primary_document"])
            content = sec.get(url).content

            # บันทึกไฟล์ลง data/raw/{TICKER}/FY{ปี}/
            dest = root / "raw" / ticker / f"FY{fy}" / f["primary_document"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)

            # 3.3 เพิ่มบรรทัดใน manifest: ข้อมูลเอกสาร + sha256 ไว้ตรวจว่าไฟล์ไม่ถูกแก้
            rec = {"doc_id": doc_id, "ticker": ticker, "form": "10-K", "fiscal_year": fy, **f,
                   "source_url": url, "local_path": str(dest), "sha256": hashlib.sha256(content).hexdigest()}
            with manifest_path.open("a", encoding="utf-8") as m:
                m.write(json.dumps(rec, ensure_ascii=False) + "\n")
            seen.add(doc_id)
            print(f"[10-K] {doc_id} ({len(content)/1e6:.1f} MB) -> {dest}")


if __name__ == "__main__":
    main()
