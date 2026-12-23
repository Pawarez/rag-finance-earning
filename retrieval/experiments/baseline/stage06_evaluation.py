import json
import math
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from stage05_dense_retrieval import search


# ==============================
# Ranking Metrics
# ==============================

def precision_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    retrieved = set(retrieved_ids[:k])

    if not relevant:
        return None

    matched = relevant.intersection(retrieved)

    return len(matched) / k


def recall_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    retrieved = set(retrieved_ids[:k])

    if not relevant:
        return None

    matched = relevant.intersection(retrieved)

    return len(matched) / len(relevant)


def hit_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    retrieved = set(retrieved_ids[:k])

    if not relevant:
        return None

    matched = relevant.intersection(retrieved)

    if matched:
        return 1

    return 0


def reciprocal_rank_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if not relevant:
        return None

    for rank, chunk_id in enumerate(
        retrieved_ids[:k], start=1
    ):
        if chunk_id in relevant:
            return 1 / rank

    return 0.0


def mean_reciprocal_rank(rr_scores):
    valid_scores = [
        s for s in rr_scores if s is not None
    ]

    if not valid_scores:
        return None

    return sum(valid_scores) / len(valid_scores)


def dcg_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)

    if not relevant:
        return None

    dcg = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids[:k], start=1
    ):
        if chunk_id in relevant:
            dcg += 1 / math.log2(rank + 1)

    return dcg


def idcg_at_k(relevant_ids, k):
    relevant = set(relevant_ids)

    if not relevant:
        return None

    ideal_count = min(len(relevant), k)
    idcg = 0.0

    for rank in range(1, ideal_count + 1):
        idcg += 1 / math.log2(rank + 1)

    return idcg


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("K must be >= 1.")

    dcg = dcg_at_k(retrieved_ids, relevant_ids, k)
    idcg = idcg_at_k(relevant_ids, k)

    if idcg is None:
        return None

    return dcg / idcg


# ==============================
# Dataset Loading
# ==============================

def load_questions(path):
    questions = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            question = json.loads(line)
            questions.append(question)

    return questions


# ==============================
# Question Evaluation
# ==============================

def evaluate_question(question, results, k):

    if k <= 0:
        raise ValueError("K must be >= 1.")

    # Ground Truth
    relevant_ids = question["relevant_chunk_ids"]

    # IDs ที่ Retriever ค้นพบ
    retrieved_ids = [
        r["chunk_id"] for r in results
    ]

    # ป้องกัน Chunk ID ซ้ำ ซึ่งอาจทำให้ DCG ผิดพลาด
    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError("Duplicate retrieved chunk IDs.")

    metrics = {
        "question_id": question["question_id"],
        "category": question["category"],
        "answerable": bool(relevant_ids),

        "k": k,
        "effective_k": min(k, len(retrieved_ids)),

        "relevant_ids": relevant_ids,
        "retrieved_ids": retrieved_ids,

        "precision": precision_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "recall": recall_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "hit": hit_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "rr": reciprocal_rank_at_k(
            retrieved_ids, relevant_ids, k
        ),
        "ndcg": ndcg_at_k(
            retrieved_ids, relevant_ids, k
        )
    }

    return metrics

def evaluate_dataset(questions, model, collection, k=5):

    all_metrics = []

    for question in questions:

        start = time.perf_counter()

        results = search(
            question["query"],
            model,
            collection,
            top_k=k
        )

        end = time.perf_counter()

        metrics = evaluate_question(question, results, k)

        metrics["latency_ms"] = (end - start) * 1000

        # TODO: เก็บ metrics ลงใน all_metrics
        all_metrics.append(metrics)

    return all_metrics

def mean_metric(scores):
    valid_scores = [
        s for s in scores if s is not None
    ]

    if not valid_scores:
        return None

    return sum(valid_scores) / len(valid_scores)

def aggregate_metrics(all_metrics):

    # เลือกเฉพาะคำถามที่มี Ground Truth
    answerable = [
        m for m in all_metrics if m["answerable"]
    ]

    summary = {
        "total_questions": len(all_metrics),

        "answerable_questions": len(answerable),

        "unanswerable_questions": (
            len(all_metrics) - len(answerable)
        ),

        "mean_precision": mean_metric(
            [m["precision"] for m in answerable]
        ),

        "mean_recall": mean_metric(
            [m["recall"] for m in answerable]
        ),

        "hit_rate": mean_metric(
            [m["hit"] for m in answerable]
        ),

        "mrr": mean_reciprocal_rank(
            [m["rr"] for m in answerable]
        ),

        "mean_ndcg": mean_metric(
            [m["ndcg"] for m in answerable]
        ),

        "mean_latency_ms": mean_metric(
            [m["latency_ms"] for m in all_metrics]
        )
    }

    return summary

def save_evaluation(all_metrics, summary, path):

    output = {
        "configuration": {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "collection": "financial_baseline",
            "retriever": "dense",
            "distance_metric": "cosine",
            "top_k": 5
        },
        "summary": summary,
        "per_question": all_metrics
    }

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)


# ==============================
# Main Experiment
# ==============================

def main():

    # 1. เชื่อมต่อ Vector Database
    client = chromadb.PersistentClient(
        path="storage/chroma"
    )

    collection = client.get_collection(
        name="financial_baseline",
        embedding_function=None
    )

    # 2. โหลด Embedding Model
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    # 3. โหลด Evaluation Dataset
    questions = load_questions(
        "data/mock/stage03_experiment_queries.jsonl"
    )

    k = 5

    all_metrics = evaluate_dataset(
        questions,
        model,
        collection,
        k
    )

    for m in all_metrics:
        print(
            m["question_id"],
            m["category"],
            m["recall"],
            m["rr"],
            m["latency_ms"]
        )

    print("Total evaluated:", len(all_metrics))

    summary = aggregate_metrics(all_metrics)

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2))

    save_evaluation(
    all_metrics,
    summary,
    "experiments/results/stage06_dense_baseline.json"
    )


if __name__ == "__main__":
    main()

