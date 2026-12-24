"""
retrieval_metrics.py
วัดผลการค้น (retrieval) ของการทดลองหนึ่งรอบ เทียบกับ evidence map ของ benchmark

นิยาม (ต่อคำถามที่ตอบได้, k = จำนวน chunk อันดับต้นที่พิจารณา)
  relevant chunk  = chunk ที่อยู่ใน evidence_map ของ evidence ใดก็ได้ของคำถามนั้น (ในชุด chunk เดียวกับรอบนี้)
  Recall@k        = สัดส่วน evidence ของคำถามที่มี chunk อย่างน้อย 1 ชิ้นอยู่ใน top-k
                    (คำถามเทียบ 2 ปีมี 2 evidence: เจอปีเดียว = 0.5)
  hit_rate@k / full_recall@k = เจออย่างน้อยหนึ่ง / ครบทุก evidence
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
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

KS = (1, 3, 5, 10, 20, 50)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def score_question(ranked: list[str], gold: dict, ev_chunks: dict[str, set], ev_year: dict[str, int], k: int) -> dict:
    top = ranked[:k]
    evs = gold["evidence_ids"]
    relevant = set().union(*(ev_chunks.get(e, set()) for e in evs)) if evs else set()
    top_ids = set(top)
    found_ev = [e for e in evs if not top_ids.isdisjoint(ev_chunks.get(e, set()))]
    rr = next((1 / rank for rank, cid in enumerate(top, 1) if cid in relevant), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(top) if c in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    years_found = {ev_year[e] for e in found_ev}
    return {
        f"recall@{k}": len(found_ev) / len(evs) if evs else 0.0,
        f"hit_rate@{k}": float(bool(found_ev)),
        f"full_recall@{k}": float(bool(evs) and len(found_ev) == len(evs)),
        f"precision@{k}": sum(c in relevant for c in top) / k,
        f"mrr@{k}": rr,
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
        f"all_years@{k}": float(all(y in years_found for y in gold["fiscal_years"])),
    }


def score_context(context: list[str], gold: dict, ev_chunks: dict[str, set], ev_year: dict[str, int]) -> dict:
    """ให้คะแนนชิ้นที่ใส่ใน context จริง จำนวนชิ้นไม่คงที่ (ไม่มีชิ้นเลย = 0 ทุกตัว)"""
    n = max(len(context), 1)  # กันหารด้วยศูนย์
    s = score_question(context, gold, ev_chunks, ev_year, n)
    return {key.replace(f"@{n}", "@budget"): value for key, value in s.items()}


def index_predictions(predictions: list[dict], budget: bool, token_budget: int | None) -> dict:
    preds = {}
    for p in predictions:
        q = p["question_id"]
        if q in preds:
            raise ValueError(f"{q}: duplicate prediction")
        ranked = p["ranked_chunks"]
        if len(set(ranked)) != len(ranked):
            raise ValueError(f"{q}: duplicate ranked chunk IDs")
        if budget:
            ctx = p.get("context_chunks")
            if ctx is None or ctx != ranked[:len(ctx)]:
                raise ValueError(f"{q}: context_chunks must be a prefix of ranked_chunks")
            tokens = p.get("context_tokens")
            if token_budget is not None and (not isinstance(tokens, int) or not 0 <= tokens <= token_budget):
                raise ValueError(f"{q}: missing or invalid context_tokens")
        preds[q] = p
    return preds


def evaluate(predictions: list[dict], gold: list[dict], emap: list[dict], evidence: list[dict],
             chunk_set: str, ks=KS, budget: bool = False, *, chunk_tickers: dict[str, str] | None = None,
             token_budget: int | None = None) -> tuple[list[dict], dict]:
    ev_chunks = {m["evidence_id"]: set(m["chunk_ids"]) for m in emap if m["chunk_set"] == chunk_set}
    if not ev_chunks:
        raise SystemExit(f"ไม่มี evidence_map ของ chunk_set '{chunk_set}'")
    ev_year = {e["evidence_id"]: e["fiscal_year"] for e in evidence}
    preds = index_predictions(predictions, budget, token_budget)
    rows = []
    for g in gold:
        if not g["answerable"] or not g["evidence_ids"]:
            continue
        for evidence_id in g["evidence_ids"]:
            if not ev_chunks.get(evidence_id) or evidence_id not in ev_year:
                raise ValueError(f"Missing evidence or chunk mapping: {evidence_id}")
        p = preds.get(g["question_id"])
        ranked = p["ranked_chunks"] if p else []
        row = {"question_id": g["question_id"], "question_type": g["question_type"], "split": g["split"],
               "n_years": len(set(g["fiscal_years"])), "has_prediction": p is not None, "n_retrieved": len(ranked)}
        for k in ks:
            row.update(score_question(ranked, g, ev_chunks, ev_year, k))
        depth = max(1, len(ranked))
        candidates = row if depth in ks else score_question(ranked, g, ev_chunks, ev_year, depth)
        row["candidate_recall"] = candidates[f"recall@{depth}"]
        row["candidate_full_recall"] = bool(candidates[f"full_recall@{depth}"])
        relevant = set().union(*(ev_chunks[e] for e in g["evidence_ids"]))
        row["first_evidence_rank"] = next((i for i, cid in enumerate(ranked, 1) if cid in relevant), None)
        if budget:
            context = p["context_chunks"] if p else []
            row["n_context"] = len(context)
            row["context_tokens"] = p.get("context_tokens") if p else None
            row.update(score_context(context, g, ev_chunks, ev_year))
            row["recall_loss"] = row["candidate_recall"] - row["recall@budget"]
            if chunk_tickers is not None:
                row["n_company_matches"] = sum(chunk_tickers[c] in g["tickers"] for c in context)
        rows.append(row)

    metric_keys = [k for k in rows[0] if "@" in k] if rows else []

    def mean_scores(rs):
        return {m: round(sum(r[m] for r in rs) / len(rs), 4) for m in metric_keys} if rs else {}

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    multi = [r for r in rows if r["n_years"] > 1]  # กลุ่มที่โจทย์วิจัยสนใจที่สุด
    summary = {
        "chunk_set": chunk_set,
        "n_questions": len(rows),
        "n_missing_predictions": sum(not r["has_prediction"] for r in rows),
        "overall": mean_scores(rows),
        "by_question_type": {t: {"n": len(rs), **mean_scores(rs)} for t, rs in sorted(by_type.items())},
        "multi_year": {"n": len(multi), **mean_scores(multi)},
    }
    first_ranks = [r["first_evidence_rank"] for r in rows if r["first_evidence_rank"] is not None]
    if rows:
        summary["candidates"] = {
            "mean_recall": round(mean(r["candidate_recall"] for r in rows), 4),
            "full_recall_count": sum(r["candidate_full_recall"] for r in rows),
            "hit_count": len(first_ranks),
            "mean_first_hit_rank": round(mean(first_ranks), 2) if first_ranks else None,
            "median_first_hit_rank": median(first_ranks) if first_ranks else None,
        }
    latency = sorted(preds[r["question_id"]]["retrieval_ms"] for r in rows
                     if r["has_prediction"] and "retrieval_ms" in preds[r["question_id"]])
    if latency:
        summary["retrieval_ms"] = {"n": len(latency), "mean": round(mean(latency), 2),
                                   "p50": median(latency), "p95": latency[math.ceil(.95 * len(latency)) - 1]}
    if budget and rows:
        toks = [r["context_tokens"] for r in rows if r["context_tokens"] is not None]
        summary["context"] = {
            "mean_chunks": round(sum(r["n_context"] for r in rows) / len(rows), 2),
            "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "max_tokens": max(toks, default=None),
            "full_recall_count": sum(int(r["full_recall@budget"]) for r in rows),
            "lost_full_recall_count": sum(r["candidate_full_recall"] and not r["full_recall@budget"] for r in rows),
            "mean_recall_loss": round(mean(r["recall_loss"] for r in rows), 4),
        }
        if token_budget and toks:
            summary["context"]["budget_utilization"] = round(mean(toks) / token_budget, 4)
        if chunk_tickers is not None:
            matches = sum(r["n_company_matches"] for r in rows)
            total = sum(r["n_context"] for r in rows)
            summary["context"]["company_context_share"] = round(matches / total, 4) if total else None
    return rows, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Retrieval metrics: Recall@k, Precision@k, MRR, nDCG, AllYears")
    ap.add_argument("--run", help="โฟลเดอร์รอบทดลอง (มี predictions.jsonl + config.json)")
    ap.add_argument("--predictions", help="path ของ predictions.jsonl (ถ้าไม่ใช้ --run)")
    ap.add_argument("--chunk-set", help="ชุด chunk ของรอบนี้ (ถ้าไม่ใช้ --run)")
    ap.add_argument("--budget", action="store_true",
                    help="คิดคะแนน @budget จาก context_chunks (ถ้าใช้ --run จะดูจาก config ให้เอง)")
    ap.add_argument("--chunks", help="ไฟล์ chunks JSONL ที่ใช้ตรวจ ticker ของ context")
    ap.add_argument("--benchmark", default="data/benchmark")
    ap.add_argument("--split", choices=["all", "pilot", "main"], default="all")
    ap.add_argument("--out", help="โฟลเดอร์ผลลัพธ์ (ค่าเริ่มต้น = โฟลเดอร์รอบ)")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = {}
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
    hashes = {name: hashlib.sha256((bench / f"{name}.jsonl").read_bytes()).hexdigest()
              for name in ("gold", "evidence_map", "evidence")}
    if cfg.get("benchmark_sha256"):
        hashes["questions"] = hashlib.sha256((bench / "questions.jsonl").read_bytes()).hexdigest()
        if hashes["questions"] != cfg["benchmark_sha256"]:
            ap.error("Questions SHA256 differs from this run. Select the matching --benchmark directory.")
    chunks_path = Path(args.chunks or f"data/processed/chunks_{chunk_set}.jsonl")
    tickers = None
    if budget and (args.chunks or chunks_path.is_file()):
        digest = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
        if cfg.get("chunks_dataset_sha256", digest) != digest:
            ap.error("Dataset SHA256 differs from this run. Select the matching --chunks file.")
        tickers = {c["chunk_id"]: c["metadata"]["ticker"] for c in load_jsonl(chunks_path)}
    gold = load_jsonl(bench / "gold.jsonl")
    if args.split != "all":
        gold = [g for g in gold if g["split"] == args.split]
    predictions = load_jsonl(pred_path)
    depth = max((len(p["ranked_chunks"]) for p in predictions), default=0)
    ks = [k for k in KS if k <= depth]
    rows, summary = evaluate(predictions, gold, load_jsonl(bench / "evidence_map.jsonl"),
                             load_jsonl(bench / "evidence.jsonl"), chunk_set, ks=ks, budget=budget,
                             chunk_tickers=tickers, token_budget=cfg.get("context_token_budget"))
    if not rows:
        ap.error("No answerable questions with evidence for this split.")
    summary["benchmark_files_sha256"] = hashes
    summary["split"] = args.split

    out.mkdir(parents=True, exist_ok=True)
    with (out / "retrieval_scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "retrieval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    o = summary["overall"]
    print(f"chunk_set={chunk_set} | {summary['n_questions']} คำถาม (ไม่มีผลค้น {summary['n_missing_predictions']})")
    for k in ks:
        keys = [key for key in o if key.endswith(f"@{k}")]
        print(" | ".join(f"{key} {o[key]:.3f}" for key in keys))
    if budget:
        c, m = summary["context"], summary["multi_year"]
        print(f"@budget: AllYears {o['all_years@budget']:.3f} | Recall {o['recall@budget']:.3f} | "
              f"FullRecall {o['full_recall@budget']:.3f} | Precision {o['precision@budget']:.3f} | "
              f"เฉลี่ย {c['mean_chunks']} ชิ้น {c['mean_tokens']} token")
        print(f"หลักฐานครบก่อนจำกัดงบ {summary['candidates']['full_recall_count']} ข้อ "
              f"หลังจำกัดงบ {c['full_recall_count']} ข้อ")
        if m["n"]:
            print(f"  คำถามหลายปี n={m['n']}: AllYears {m['all_years@budget']:.3f}  Recall {m['recall@budget']:.3f}")
    if 5 in ks:
        for t, s in summary["by_question_type"].items():
            print(f"  {t:<16} n={s['n']:<4} Recall@5 {s['recall@5']:.3f}  AllYears@5 {s['all_years@5']:.3f}")
    print(f"ผลลัพธ์: {out / 'retrieval_scores.csv'}, {out / 'retrieval_summary.json'}")


if __name__ == "__main__":
    main()
