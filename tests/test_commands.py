# ตรวจคำสั่งของ rag.py และการบันทึกผล โดยไม่เปิดดัชนีหรือโหลดโมเดลจริง
import json
from unittest.mock import Mock

import pytest
import requests

import rag
from src import experiment, rag_system
from src.config import full_chunk_set_name
from src.evaluation.resources import summarize
from src.generation import llm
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
    assert rest == [False, "test", None, False, False, "all", None]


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
    monkeypatch.setattr(experiment, "unload_model", Mock())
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
    monkeypatch.setattr(experiment, "unload_model", Mock())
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


def run_questions(monkeypatch, tmp_path, count, failing=(), unload_every=2):
    # รัน save_predictions กับโมเดลปลอม คืน (ข้อที่ถูกถาม, จำนวนครั้งที่ unload)
    asked, unload = [], Mock()

    def fake(rag, question):
        asked.append(question)
        result = {"results": [], "citations": {}, "context_tokens": 1, "retrieval_ms": 1}
        if question in failing:
            return result | {"error": "down"}
        return result | {"answer": "x", "input_tokens": 1, "output_tokens": 1, "total_ms": 1}

    monkeypatch.setattr(experiment, "answer", fake)
    monkeypatch.setattr(experiment, "unload_model", unload)
    questions = [{"question_id": f"q-{n}", "question": f"{n}"} for n in range(count)]
    experiment.save_predictions(tmp_path, {"use_llm": True, "cfg": {"generation": {"unload_every": unload_every}}}, questions)
    return asked, unload.call_count


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_unloads_every_n_questions_and_marks_first_after_load(monkeypatch, tmp_path):
    asked, unloads = run_questions(monkeypatch, tmp_path, 5)
    assert len(asked) == 5 and unloads == 3  # ก่อนข้อ 0, 2, 4
    assert [row["first_after_load"] for row in read_lines(tmp_path / "memory.jsonl")] == [True, False, True, False, True]


def test_question_after_a_crash_counts_as_after_load(monkeypatch, tmp_path):
    run_questions(monkeypatch, tmp_path, 3, failing=("0",), unload_every=0)
    assert [row["first_after_load"] for row in read_lines(tmp_path / "memory.jsonl")] == [True, True, False]


def test_resume_runs_only_failed_cut_off_and_missing_questions(monkeypatch, tmp_path):
    run_questions(monkeypatch, tmp_path, 3, failing=("1",))
    with (tmp_path / "predictions.jsonl").open("a") as file:
        file.write('{"question_id": "q-3", "ran')  # เครื่องดับระหว่างเขียน
    experiment.keep_finished(tmp_path, use_llm=True)
    asked, _ = run_questions(monkeypatch, tmp_path, 5)
    assert asked == ["1", "3", "4"]
    ids = [row["question_id"] for row in read_lines(tmp_path / "predictions.jsonl")]
    assert sorted(ids) == ["q-0", "q-1", "q-2", "q-3", "q-4"]


def test_resume_stops_when_settings_changed(tmp_path):
    experiment.save_run_config(tmp_path, {"top_k": 50, "created_at": "a"})
    experiment.check_same_config(tmp_path, {"top_k": 50, "created_at": "b"})
    with pytest.raises(SystemExit, match="top_k"):
        experiment.check_same_config(tmp_path, {"top_k": 20, "created_at": "b"})


def test_tune_subset_never_contains_test_questions():
    saved = json.loads(experiment.TUNE_LIST.read_text(encoding="utf-8"))
    questions = [{"question_id": name} for name in saved["test_ids"] + saved["tune_ids"]]
    chosen = {q["question_id"] for q in experiment.choose_questions(questions, "tune", None)}
    assert chosen == set(saved["tune_ids"]) and not chosen & set(saved["test_ids"])
    assert len(experiment.choose_questions(questions, "tune", 60)) == 60


def test_time_ignores_first_question_after_load():
    rows = [{"question_id": "a", "total_ms": 9000, "input_tokens": 10}, {"question_id": "b", "total_ms": 4000, "input_tokens": 20}]
    report = summarize(rows, {"a"})
    assert report["total_ms"]["mean"] == 4000 and report["n_excluded_from_time"] == 1
    assert report["input_tokens"]["mean"] == 15


def test_unload_waits_until_model_is_gone(monkeypatch):
    replies = [{"models": [{"name": "qwen"}]}, {"models": []}]
    post, get = Mock(), Mock(side_effect=lambda *args, **kwargs: Mock(json=lambda: replies.pop(0)))
    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.requests, "get", get)
    monkeypatch.setattr(llm.time, "sleep", Mock())
    llm.unload_model({"host": "http://x", "model": "qwen"})
    assert post.call_args.kwargs["json"] == {"model": "qwen", "keep_alive": 0}
    assert get.call_count == 2 and get.call_args.kwargs["timeout"] >= 30
