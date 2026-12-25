"""เลือกวิธีค้นโดยใช้ชุดข้อมูลเดียวกันได้ทุกวิธี"""
from . import dense


def get_retriever(config: dict):
    """ป้องกันการรัน Dense แล้วบันทึกว่าใช้วิธีที่ยังไม่รองรับ"""
    method = config["method"]
    if method != "dense":
        raise ValueError(f"ยังไม่รองรับ retriever '{method}' ขณะนี้ใช้ dense ได้เท่านั้น")
    for option in ("filter_year", "filter_ticker", "reranking"):
        if config.get(option, False) is not False:
            raise ValueError(f"ยังไม่รองรับ retrieval.{option} กรุณาตั้งเป็น false")
    return dense.search
