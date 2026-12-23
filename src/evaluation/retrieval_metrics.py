"""
retrieval_metrics.py
วัดผลการค้น (retrieval) ของการทดลองหนึ่งรอบ เทียบกับ evidence map ของ benchmark

นิยาม (ต่อคำถามที่ตอบได้, k = จำนวน chunk อันดับต้นที่พิจารณา)
  relevant chunk  = chunk ที่อยู่ใน evidence_map ของ evidence ใดก็ได้ของคำถามนั้น (ในชุด chunk เดียวกับรอบนี้)
  Recall@k        = สัดส่วน evidence ของคำถามที่มี chunk อย่างน้อย 1 ชิ้นอยู่ใน top-k
                    (คำถามเทียบ 2 ปีมี 2 evidence: เจอปีเดียว = 0.5)
  Precision@k     = จำนวน relevant chunk ใน top-k / k
  MRR             = 1 / อันดับของ relevant chunk ตัวแรก (ไม่เจอใน top-k = 0)
  nDCG@k          = relevance แบบ 0/1 ต่อ chunk
  AllYears@k      = 1 ถ้าทุกปีงบใน gold.fiscal_years มี evidence ที่ถูกค้นเจอใน top-k (ครบทุกปีไหม)
คำถามที่ตอบไม่ได้ (answerable = false) ไม่นำมาคิด retrieval metrics

รอบที่คุมงบ token (config มี context_token_budget) ได้คะแนน @budget เพิ่ม คิดจาก context_chunks ทุกชิ้น
  recall / mrr / all_years @budget  = นิยามเดิม แต่ดูทุกชิ้นที่ใส่ใน context จริง
  precision@budget                  = หารด้วยจำนวนชิ้นที่ใส่จริง (แต่ละข้อไม่เท่ากัน)
  full_recall@budget                = 1 ถ้าเจอหลักฐานครบทุกชิ้น

วิธีใช้:
    .venv\\Scripts\\python -m src.evaluation.retrieval_metrics --run experiments/c_naive_k5
    (โฟลเดอร์รอบต้องมี predictions.jsonl และ config.json ที่ระบุ chunk_set)
    .venv\\Scripts\\python -m src.evaluation.retrieval_metrics --predictions p.jsonl --chunk-set naive --out out_dir
ผลลัพธ์: {out}/retrieval_scores.csv (รายข้อ) และ {out}/retrieval_summary.json (ภาพรวม + แยกประเภทคำถาม)
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

KS = (1, 3, 5, 10)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def score_question(ranked: list[str], gold: dict, ev_chunks: dict[str, set], ev_year: dict[str, int], k: int) -> dict:
    top = ranked[:k]
    evs = gold["evidence_ids"]
    relevant = set().union(*(ev_chunks.get(e, set()) for e in evs)) if evs else set()
    found_ev = [e for e in evs if ev_chunks.get(e, set()) & set(top)]
    rr = next((1 / (i + 1) for i, c in enumerate(top) if c in relevant), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(top) if c in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    years_found = {ev_year[e] for e in found_ev}
    return {
        f"recall@{k}": len(found_ev) / len(evs) if evs else 0.0,
        f"precision@{k}": sum(c in relevant for c in top) / k,
        f"mrr@{k}": rr,
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
        f"all_years@{k}": float(all(y in years_found for y in gold["fiscal_years"])),
    }


def score_context(context: list[str], gold: dict, ev_chunks: dict[str, set], ev_year: dict[str, int]) -> dict:
    """ให้คะแนนชิ้นที่ใส่ใน context จริง จำนวนชิ้นไม่คงที่ (ไม่มีชิ้นเลย = 0 ทุกตัว)"""
    n = max(len(context), 1)  # กันหารด้วยศูนย์
    s = score_question(context, gold, ev_chunks, ev_year, n)
    out = {f"{m}@budget": s[f"{m}@{n}"] for m in ("recall", "precision", "mrr", "all_years")}
    out["full_recall@budget"] = float(out["recall@budget"] == 1.0)
    return out


def evaluate(predictions: list[dict], gold: list[dict], emap: list[dict], evidence: list[dict],
             chunk_set: str, ks=KS, budget: bool = False) -> tuple[list[dict], dict]:
    ev_chunks = {m["evidence_id"]: set(m["chunk_ids"]) for m in emap if m["chunk_set"] == chunk_set}
    if not ev_chunks:
        raise SystemExit(f"ไม่มี evidence_map ของ chunk_set '{chunk_set}'")
    ev_year = {e["evidence_id"]: e["fiscal_year"] for e in evidence}
    preds = {p["question_id"]: p for p in predictions}
    if budget:
        no_ctx = [q for q, p in preds.items() if "context_chunks" not in p]
        if no_ctx:
            raise SystemExit(f"รอบที่คุมงบ token ต้องมี context_chunks ทุกข้อ ขาด {len(no_ctx)} ข้อ เช่น {no_ctx[:3]}")
    rows = []
    for g in gold:
        if not g["answerable"] or not g["evidence_ids"]:
            continue
        p = preds.get(g["question_id"])
        ranked = p["ranked_chunks"] if p else []
        row = {"question_id": g["question_id"], "question_type": g["question_type"], "split": g["split"],
               "n_years": len(set(g["fiscal_years"])), "has_prediction": p is not None, "n_retrieved": len(ranked)}
        for k in ks:
            row.update(score_question(ranked, g, ev_chunks, ev_year, k))
        if budget:
            context = p["context_chunks"] if p else []
            row["n_context"] = len(context)
            row["context_tokens"] = p.get("context_tokens") if p else None
            row.update(score_context(context, g, ev_chunks, ev_year))
        rows.append(row)

    metric_keys = [k for k in rows[0] if "@" in k] if rows else []

    def mean(rs):
        return {m: round(sum(r[m] for r in rs) / len(rs), 4) for m in metric_keys} if rs else {}

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    multi = [r for r in rows if r["n_years"] > 1]  # กลุ่มที่โจทย์วิจัยสนใจที่สุด
    summary = {
        "chunk_set": chunk_set,
        "n_questions": len(rows),
        "n_missing_predictions": sum(not r["has_prediction"] for r in rows),
        "overall": mean(rows),
        "by_question_type": {t: {"n": len(rs), **mean(rs)} for t, rs in sorted(by_type.items())},
        "multi_year": {"n": len(multi), **mean(multi)},
    }
    if budget and rows:
        toks = [r["context_tokens"] for r in rows if r["context_tokens"] is not None]
        summary["context"] = {
            "mean_chunks": round(sum(r["n_context"] for r in rows) / len(rows), 2),
            "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "max_tokens": max(toks, default=None),
        }
    return rows, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Retrieval metrics: Recall@k, Precision@k, MRR, nDCG, AllYears")
    ap.add_argument("--run", help="โฟลเดอร์รอบทดลอง (มี predictions.jsonl + config.json)")
    ap.add_argument("--predictions", help="path ของ predictions.jsonl (ถ้าไม่ใช้ --run)")
    ap.add_argument("--chunk-set", help="ชุด chunk ของรอบนี้ (ถ้าไม่ใช้ --run)")
    ap.add_argument("--budget", action="store_true",
                    help="คิดคะแนน @budget จาก context_chunks (ถ้าใช้ --run จะดูจาก config ให้เอง)")
    ap.add_argument("--benchmark", default="data/benchmark")
    ap.add_argument("--split", choices=["all", "pilot", "main"], default="all")
    ap.add_argument("--out", help="โฟลเดอร์ผลลัพธ์ (ค่าเริ่มต้น = โฟลเดอร์รอบ)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if args.run:
        run = Path(args.run)
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        pred_path, chunk_set, out = run / "predictions.jsonl", cfg["chunk_set"], Path(args.out or run)
        budget = args.budget or cfg.get("context_token_budget") is not None
    else:
        if not (args.predictions and args.chunk_set):
            ap.error("ต้องใส่ --run หรือ --predictions พร้อม --chunk-set")
        pred_path, chunk_set = Path(args.predictions), args.chunk_set
        out = Path(args.out or Path(args.predictions).parent)
        budget = args.budget

    bench = Path(args.benchmark)
    gold = load_jsonl(bench / "gold.jsonl")
    if args.split != "all":
        gold = [g for g in gold if g["split"] == args.split]
    rows, summary = evaluate(load_jsonl(pred_path), gold, load_jsonl(bench / "evidence_map.jsonl"),
                             load_jsonl(bench / "evidence.jsonl"), chunk_set, budget=budget)
    summary["split"] = args.split

    out.mkdir(parents=True, exist_ok=True)
    with (out / "retrieval_scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "retrieval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    o = summary["overall"]
    print(f"chunk_set={chunk_set} | {summary['n_questions']} คำถาม (ไม่มีผลค้น {summary['n_missing_predictions']})")
    print(f"Recall@5 {o['recall@5']:.3f} | Precision@5 {o['precision@5']:.3f} | MRR@10 {o['mrr@10']:.3f} | "
          f"nDCG@5 {o['ndcg@5']:.3f} | AllYears@5 {o['all_years@5']:.3f}")
    if budget:
        c, m = summary["context"], summary["multi_year"]
        print(f"@budget: AllYears {o['all_years@budget']:.3f} | Recall {o['recall@budget']:.3f} | "
              f"FullRecall {o['full_recall@budget']:.3f} | Precision {o['precision@budget']:.3f} | "
              f"เฉลี่ย {c['mean_chunks']} ชิ้น {c['mean_tokens']} token")
        print(f"  คำถามหลายปี n={m['n']}: AllYears {m['all_years@budget']:.3f}  Recall {m['recall@budget']:.3f}")
    for t, s in summary["by_question_type"].items():
        print(f"  {t:<16} n={s['n']:<4} Recall@5 {s['recall@5']:.3f}  AllYears@5 {s['all_years@5']:.3f}")
    print(f"ผลลัพธ์: {out / 'retrieval_scores.csv'}, {out / 'retrieval_summary.json'}")


if __name__ == "__main__":
    main()
