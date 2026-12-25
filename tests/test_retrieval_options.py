"""ตรวจตัวเลือกวิธีค้นและชุดข้อมูลโดยไม่ต้องเปิดดัชนีหรือโหลดโมเดล"""
from pathlib import Path
from unittest.mock import Mock

import pytest

import rag
from src import pipeline
from src.evaluation import retrieval_metrics
from src.retrieval import get_retriever
from src.retrieval.dense import search
from src.retrieval.dense import retriever


@pytest.mark.parametrize("short", ["sentence", "json", "markdown", "csv", "flat"])
def test_chunk_names(short):
    full = f"table_aware_{short}"
    assert pipeline.resolve_chunk_set(short) == pipeline.resolve_chunk_set(full) == full


def test_dense_compatible_import_and_names():
    assert get_retriever({"method": "dense"}) is search is retriever.search
    assert pipeline.resolve_chunk_set("naive") == "naive"
    assert pipeline.resolve_chunk_set("plain_text") == "table_aware_flat"
    with pytest.raises(ValueError, match="chunk_set"):
        pipeline.resolve_chunk_set("table_aware")


@pytest.mark.parametrize("option", ["filter_year", "filter_ticker", "reranking"])
def test_pending_options_cannot_silently_run_dense(option):
    with pytest.raises(ValueError, match=option):
        get_retriever({"method": "dense", option: True})


def test_cli_selection_and_legacy_config(tmp_path, monkeypatch, capsys):
    path = tmp_path / "rag.yaml"
    args = ["--config", str(path)]
    index, ask, run = Mock(), Mock(), Mock()
    monkeypatch.setattr(pipeline, "cmd_index", index)
    monkeypatch.setattr(pipeline, "cmd_ask", ask)
    monkeypatch.setattr(pipeline, "cmd_run", run)

    path.write_text("data: {default_chunk_set: table_aware_csv}\nretrieval: {method: dense}\n")
    pipeline.main([*args, "index"])
    assert index.call_args.args[1] == "table_aware_csv"

    path.write_text("data: {}\nretrieval: {method: dense, chunk_set: sentence}\n")
    pipeline.main([*args, "ask", "Revenue?", "--no-llm"])
    assert ask.call_args.args[1:] == ("table_aware_sentence", "Revenue?", False)
    with pytest.raises(SystemExit) as exc:
        pipeline.main([*args, "run", "--run-id", "test", "--retriever", "hybrid"])
    assert exc.value.code == 2 and "hybrid" in capsys.readouterr().err
    run.assert_not_called()

    path.write_text("data: {}\nretrieval: {method: hybrid, chunk_set: naive}\n")
    pipeline.main([*args, "run", "--run-id", "test", "--retriever", "dense", "--chunk-set", "json", "--no-llm"])
    cfg, chunk_set, run_id, experiment, use_llm, overwrite = run.call_args.args
    assert cfg["retrieval"]["method"] == "dense"
    assert chunk_set == cfg["retrieval"]["chunk_set"] == "table_aware_json"
    assert (run_id, experiment, use_llm, overwrite) == ("test", "lab01", False, False)


@pytest.mark.parametrize("flag", ["--hybrid", "--year", "--rerank"])
def test_short_command_rejects_pending_features(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        rag.main(["naive", flag])
    assert exc.value.code == 2 and flag in capsys.readouterr().err


@pytest.mark.parametrize("name,full,experiment", [
    ("naive", "naive", "C"),
    ("sentence", "table_aware_sentence", "lab01"),
])
def test_short_command_scores_the_new_run(name, full, experiment, monkeypatch, tmp_path):
    config = tmp_path / "rag.yaml"
    config.write_text("data:\n  questions: bench/questions.jsonl\n  chunks: chunks_{chunk_set}.jsonl\n"
                      "retrieval: {method: dense}\nruns_dir: results\n")
    run = Mock(side_effect=lambda cfg, chunks, run_id, exp, **kw: Path(cfg["runs_dir"]) / run_id)
    score = Mock()
    monkeypatch.setattr(pipeline, "cmd_run", run)
    monkeypatch.setattr(retrieval_metrics, "main", score)
    ids = set()
    for flags in ([], [], ["--llm"]):
        rag.main([name, "--config", str(config), *flags])
        cfg, selected, run_id, exp = run.call_args.args
        assert (selected, exp) == (full, experiment)
        assert run.call_args.kwargs == {"use_llm": bool(flags), "overwrite": False}
        assert cfg["runs_dir"] == Path("results") / "dense" / name
        assert run_id not in ids
        ids.add(run_id)
        score.assert_called_with(["--run", str(cfg["runs_dir"] / run_id), "--benchmark", "bench",
                                  "--chunks", f"chunks_{full}.jsonl"])
    assert score.call_count == 3
