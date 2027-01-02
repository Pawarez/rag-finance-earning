# ตรวจคำสั่งของ rag.py และการบันทึกผล โดยไม่เปิดดัชนีหรือโหลดโมเดลจริง
import json
from unittest.mock import Mock

import pytest
import requests

import rag
from src import experiment, rag_system
from src.config import full_chunk_set_name
from src.retrieval import dense, get_retriever

CONFIG = """
data: {chunks: "chunks_{chunk_set}.jsonl", questions: QUESTIONS}
embedding: {model: minilm, company_prefix: true}
retrieval: {method: METHOD, chunk_set: sentence, top_k: 50}
context: {header: source, max_evidence_tokens: 2048, tokenizer: qwen}
generation: {model: qwen}
runs_dir: RUNS
"""


@pytest.fixture
def config(tmp_path):
    # เขียน config ชั่วคราว คืนฟังก์ชันที่ให้ path ของไฟล์
    def write(method="dense"):
        questions = tmp_path / "questions.jsonl"
        questions.write_text('{"question_id": "q-1", "question": "Revenue?"}\n')
        text = CONFIG.replace("QUESTIONS", str(questions)).replace("METHOD", method).replace("RUNS", str(tmp_path / "runs"))
        path = tmp_path / "rag.yaml"
        path.write_text(text)
        return str(path)
    return write


@pytest.mark.parametrize("short", ["sentence", "json", "markdown", "csv", "flat"])
def test_short_and_full_chunk_names(short):
    full = f"table_aware_{short}"
    assert full_chunk_set_name(short) == full_chunk_set_name(full) == full


def test_other_chunk_names():
    assert full_chunk_set_name("naive") == "naive"
    assert full_chunk_set_name("plain_text") == "table_aware_flat"
    with pytest.raises(ValueError, match="chunk_set"):
        full_chunk_set_name("table_aware")


@pytest.mark.parametrize("option", ["filter_year", "filter_ticker", "reranking"])
def test_unfinished_options_stop_instead_of_running_dense(option):
    assert get_retriever({"method": "dense"}) is dense.search
    with pytest.raises(ValueError, match=option):
        get_retriever({"method": "dense", option: True})


def test_unsupported_method_stops_before_any_work(config, monkeypatch, capsys):
    run = Mock()
    monkeypatch.setattr(rag, "run_experiment", run)
    with pytest.raises(SystemExit) as stop:
        rag.main(["run", "--config", config("hybrid")])
    assert stop.value.code == 2 and "hybrid" in capsys.readouterr().err
    run.assert_not_called()


def test_command_line_overrides_config(config, monkeypatch):
    index, load, ask, run = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(rag, "build_index", index)
    monkeypatch.setattr(rag, "load_rag", load)
    monkeypatch.setattr(rag, "ask", ask)
    monkeypatch.setattr(rag, "run_experiment", run)
    path = config()

    rag.main(["index", "--config", path])
    assert index.call_args.args[0]["retrieval"]["chunk_set"] == "table_aware_sentence"

    rag.main(["ask", "Revenue?", "--config", path, "--no-llm"])
    assert load.call_args.kwargs == {"use_llm": False} and ask.call_args.args[1] == "Revenue?"

    rag.main(["run", "--config", path, "--chunk-set", "json", "--no-llm", "--run-id", "test"])
    cfg, *rest = run.call_args.args
    assert cfg["retrieval"]["chunk_set"] == "table_aware_json"
    assert cfg["data"]["chunks"] == "chunks_table_aware_json.jsonl"
    assert rest == [False, "test", None, False]


def fake_load_rag(cfg, use_llm):
    collection = Mock()
    collection.name = "collection"
    collection.count.return_value = 1
    return {"cfg": cfg, "use_llm": use_llm, "chunks_sha": "sha", "collection": collection, "model": Mock(device="cpu")}


def fake_answer(rag, question):
    assert question == "Revenue?"
    return {
        "results": [{"chunk_id": "a", "score": 0.5}, {"chunk_id": "b", "score": 0.4}],
        "citations": {"S1": {"chunk_id": "a"}}, "context_tokens": 10, "retrieval_ms": 1.234,
        **({"answer": "100 [S1]", "input_tokens": 5, "output_tokens": 2, "total_ms": 9.876} if rag["use_llm"] else {})}


@pytest.mark.parametrize("name,short,expected_experiment", [("naive", "naive", "C"), ("sentence", "sentence", "lab01")])
@pytest.mark.parametrize("use_llm", [False, True])
def test_run_saves_and_scores(name, short, expected_experiment, use_llm, config, monkeypatch, tmp_path):
    score = Mock()
    monkeypatch.setattr(experiment, "load_rag", fake_load_rag)
    monkeypatch.setattr(experiment, "answer", fake_answer)
    monkeypatch.setattr(experiment, "save_resources", Mock())
    monkeypatch.setattr(experiment, "answer_metrics", Mock())
    monkeypatch.setattr(experiment.retrieval_metrics, "main", score)
    command = ["run", "--config", config(), "--chunk-set", name] + ([] if use_llm else ["--no-llm"])
    rag.main(command)
    rag.main(command)

    folders = list((tmp_path / "runs" / "dense" / short).iterdir())
    assert len(folders) == 2  # ตั้งชื่อไม่ซ้ำ ไม่เขียนทับกัน
    for folder in folders:
        saved = json.loads((folder / "config.json").read_text())
        assert (saved["run_id"], saved["experiment"]) == (folder.name, expected_experiment)
        assert saved["llm_model"] == ("qwen" if use_llm else None)
        prediction = json.loads((folder / "predictions.jsonl").read_text())
        assert prediction["ranked_chunks"] == ["a", "b"] and prediction["context_chunks"] == ["a"]
        assert prediction.get("cited_ids") == (["a"] if use_llm else None)
    assert {call.args[0][1] for call in score.call_args_list} == {str(f) for f in folders}


def test_run_refuses_to_overwrite(config, monkeypatch):
    monkeypatch.setattr(experiment, "load_rag", fake_load_rag)
    monkeypatch.setattr(experiment, "answer", fake_answer)
    monkeypatch.setattr(experiment, "save_resources", Mock())
    monkeypatch.setattr(experiment, "answer_metrics", Mock())
    monkeypatch.setattr(experiment.retrieval_metrics, "main", Mock())
    command = ["run", "--config", config(), "--run-id", "same", "--no-llm"]
    rag.main(command)
    with pytest.raises(SystemExit, match="overwrite"):
        rag.main(command)
    rag.main(command + ["--overwrite"])


def test_llm_failure_keeps_retrieval_result(monkeypatch):
    fake = {"use_llm": True, "cfg": {"generation": {}}}
    monkeypatch.setattr(rag_system, "search", lambda rag, question: ["chunk"])
    monkeypatch.setattr(rag_system, "apply_boost", lambda rag, question, chunks: chunks)
    monkeypatch.setattr(rag_system, "make_context", lambda rag, chunks: ("context", {}, 3))
    monkeypatch.setattr(rag_system, "generate_answer", Mock(side_effect=requests.ConnectionError("down")))
    result = rag_system.answer(fake, "Revenue?")
    assert result["results"] == ["chunk"] and result["error"] == "down" and "answer" not in result
