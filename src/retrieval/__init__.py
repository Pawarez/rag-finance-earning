"""เลือกวิธีค้นตาม configs/rag.yaml เทคนิคใหม่ให้เพิ่มเป็นไฟล์ใหม่ในโฟลเดอร์นี้"""
from src.retrieval import dense

NOT_READY = ("filter_year", "filter_ticker", "reranking")


def get_retriever(settings: dict):
    """หยุดทันทีถ้าเลือกสิ่งที่ยังไม่มี เพื่อไม่ให้บันทึกผลผิดชื่อวิธี"""
    if settings["method"] != "dense":
        raise ValueError(f"ยังไม่รองรับ retriever '{settings['method']}' ขณะนี้ใช้ dense ได้เท่านั้น")
    for option in NOT_READY:
        if settings.get(option, False) is not False:
            raise ValueError(f"ยังไม่รองรับ retrieval.{option} กรุณาตั้งเป็น false")
    return dense.search
