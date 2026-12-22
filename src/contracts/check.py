"""
check.py
ตรวจไฟล์ที่ส่งต่อกันในทีมตาม schema (schemas/*.schema.json) และตรวจการอ้างอิงข้ามไฟล์

  1. ทุกบรรทัดตรงตาม JSON Schema (draft 2020-12)
  2. การอ้างอิงข้ามไฟล์ถูกต้อง
     - questions.jsonl กับ gold.jsonl มี question_id ชุดเดียวกัน และไม่ซ้ำ
     - evidence_ids ใน gold มีอยู่ใน evidence.jsonl
     - chunk_ids ใน evidence_map มีอยู่จริงในไฟล์ chunks ของชุดนั้น
     - chunk_set ใน metadata ตรงกับชื่อไฟล์ chunks_{chunk_set}.jsonl
     - predictions: question_id อยู่ใน benchmark, ranked_chunks อยู่ใน chunk_set ของรอบ, scores ยาวเท่า ranked_chunks
     - รอบที่คุมงบ token: ทุกข้อมี context_chunks + context_tokens, ไม่เกินงบ และเป็นอันดับต้นต่อเนื่องของ ranked_chunks

วิธีใช้:
    .venv\\Scripts\\python -m src.contracts.check                          # ตรวจข้อมูลฝั่งฮีโร่ทั้งหมด
    .venv\\Scripts\\python -m src.contracts.check --run experiments/c_naive # ตรวจผลรอบทดลองของเจด้วย
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

SCHEMAS = Path("schemas")
MAX_ERRORS = 5


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def validator(name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def check_budget(cfg: dict, preds: list[dict]) -> list[str]:
    """ตรวจกติกาการเติม context ตามงบ token (เรียกเฉพาะรอบที่ config มี context_token_budget)"""
    budget, errs = cfg["context_token_budget"], []
    if cfg.get("metadata_filter") != bool(cfg.get("filter_ticker") or cfg.get("filter_year")):
        errs.append("config: metadata_filter ไม่ตรงกับ filter_ticker / filter_year")
    for p in preds:
        q, ctx, n = p["question_id"], p.get("context_chunks"), p.get("context_tokens")
        if ctx is None or n is None:
            errs.append(f"{q}: ต้องมี context_chunks และ context_tokens")
            continue
        if n > budget:
            errs.append(f"{q}: ใช้ {n} token เกินงบ {budget}")
        if ctx != p.get("ranked_chunks", [])[:len(ctx)]:
            errs.append(f"{q}: context_chunks ต้องเป็นอันดับต้นของ ranked_chunks ต่อเนื่องกัน ห้ามข้ามชิ้น")
    return errs


class Report:
    def __init__(self):
        self.failed = False

    def result(self, label: str, errors: list[str], n: int | None = None):
        size = f" ({n} รายการ)" if n is not None else ""
        if errors:
            self.failed = True
            print(f"[ไม่ผ่าน] {label}{size}: {len(errors)} ปัญหา")
            for e in errors[:MAX_ERRORS]:
                print(f"         - {e}")
        else:
            print(f"[ผ่าน]   {label}{size}")


def check_records(rep: Report, label: str, rows: list[dict], schema: str, key: str | None = None):
    v = validator(schema)
    errors = []
    for i, r in enumerate(rows):
        for e in v.iter_errors(r):
            where = "/".join(map(str, e.absolute_path)) or "(root)"
            errors.append(f"บรรทัด {i + 1} {r.get(key, '') if key else ''} @ {where}: {e.message[:160]}")
    if key:
        dup = [k for k, c in Counter(r.get(key) for r in rows).items() if c > 1]
        errors += [f"{key} ซ้ำ: {d}" for d in dup[:MAX_ERRORS]]
    rep.result(f"{label} ตรง schema {schema}", errors, len(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description="ตรวจไฟล์ส่งต่อตาม schema")
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", nargs="*", default=[], help="โฟลเดอร์รอบทดลอง experiments/{run_id}")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    data = Path(args.data)
    rep = Report()

    # ตัวอย่างใน schema ต้องผ่าน schema ของตัวเอง
    errs = []
    for p in sorted(SCHEMAS.glob("*.schema.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        v = validator(p.name.removesuffix(".schema.json"))
        errs += [f"{p.name} example: {e.message[:120]}" for ex in s.get("examples", []) for e in v.iter_errors(ex)]
    rep.result("ตัวอย่างใน schemas/", errs)

    manifest = data / "catalog" / "manifest.jsonl"
    if manifest.exists():
        check_records(rep, "manifest.jsonl", load_jsonl(manifest), "document", "doc_id")

    chunk_ids: dict[str, set] = {}
    for f in sorted((data / "processed").glob("chunks_*.jsonl")):
        cset = f.stem.removeprefix("chunks_")
        rows = load_jsonl(f)
        check_records(rep, f.name, rows, "chunk", "chunk_id")
        bad = [r["chunk_id"] for r in rows if r["metadata"].get("chunk_set") != cset]
        rep.result(f"{f.name} metadata.chunk_set = '{cset}'", [f"{b}" for b in bad])
        chunk_ids[cset] = {r["chunk_id"] for r in rows}

    bench = data / "benchmark"
    if (bench / "questions.jsonl").exists():
        qs = load_jsonl(bench / "questions.jsonl")
        gold = load_jsonl(bench / "gold.jsonl")
        evidence = load_jsonl(bench / "evidence.jsonl")
        emap = load_jsonl(bench / "evidence_map.jsonl")
        check_records(rep, "questions.jsonl", qs, "benchmark_question", "question_id")
        check_records(rep, "gold.jsonl", gold, "benchmark_gold", "question_id")
        check_records(rep, "evidence.jsonl", evidence, "benchmark_evidence", "evidence_id")
        check_records(rep, "evidence_map.jsonl", emap, "benchmark_evidence_map")

        qids, gids = {q["question_id"] for q in qs}, {g["question_id"] for g in gold}
        rep.result("questions กับ gold มี question_id ชุดเดียวกัน",
                   [f"ไม่มีใน gold: {x}" for x in qids - gids] + [f"ไม่มีใน questions: {x}" for x in gids - qids])
        evids = {e["evidence_id"] for e in evidence}
        rep.result("evidence_ids ใน gold มีอยู่ใน evidence.jsonl",
                   [f"{g['question_id']}: {e}" for g in gold for e in g["evidence_ids"] if e not in evids])
        errs = []
        pairs = Counter((m["evidence_id"], m["chunk_set"]) for m in emap)
        errs += [f"ซ้ำ: {p}" for p, c in pairs.items() if c > 1]
        for m in emap:
            if m["chunk_set"] not in chunk_ids:
                errs.append(f"ไม่มีไฟล์ chunks_{m['chunk_set']}.jsonl")
                continue
            errs += [f"{m['evidence_id']} @ {m['chunk_set']}: ไม่มี {c}" for c in m["chunk_ids"]
                     if c not in chunk_ids[m["chunk_set"]]]
            if not m["chunk_ids"]:
                errs.append(f"{m['evidence_id']} @ {m['chunk_set']}: ไม่มี chunk ที่ตรง")
        missing = [f"{e} ไม่มี map ของ {c}" for e in evids for c in chunk_ids if (e, c) not in pairs]
        rep.result("evidence_map ครบทุก evidence x ทุกชุด chunk และ chunk_ids มีอยู่จริง", errs + missing, len(emap))
    else:
        qids = set()

    for run in map(Path, args.run):
        cfg_path, pred_path = run / "config.json", run / "predictions.jsonl"
        if not (cfg_path.exists() and pred_path.exists()):
            rep.result(f"{run}", [f"ต้องมี {cfg_path.name} และ {pred_path.name}"])
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        check_records(rep, f"{run.name}/config.json", [cfg], "run_config")
        preds = load_jsonl(pred_path)
        check_records(rep, f"{run.name}/predictions.jsonl", preds, "prediction", "question_id")
        known = chunk_ids.get(cfg.get("chunk_set"), set())
        errs = []
        for p in preds:
            if qids and p["question_id"] not in qids:
                errs.append(f"{p['question_id']}: ไม่อยู่ใน questions.jsonl")
            if len(p.get("scores", [])) != len(p.get("ranked_chunks", [])):
                errs.append(f"{p['question_id']}: scores ยาวไม่เท่า ranked_chunks")
            if known:
                errs += [f"{p['question_id']}: {c} ไม่อยู่ในชุด {cfg['chunk_set']}"
                         for c in p.get("ranked_chunks", []) + p.get("context_chunks", []) + p.get("cited_ids", []) if c not in known][:2]
        if qids:
            errs += [f"ไม่มีผลของ {q}" for q in sorted(qids - {p["question_id"] for p in preds})]
        rep.result(f"{run.name}: อ้างอิง question_id / chunk_id ถูกต้องและครบทุกข้อ", errs, len(preds))

        if cfg.get("context_token_budget") is not None:
            rep.result(f"{run.name}: context อยู่ในงบ {cfg['context_token_budget']} token", check_budget(cfg, preds), len(preds))

    print("สรุป:", "ไม่ผ่าน" if rep.failed else "ผ่านทั้งหมด")
    sys.exit(1 if rep.failed else 0)


if __name__ == "__main__":
    main()
