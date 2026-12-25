"""ทดสอบโหมดสนทนาโดยไม่เปิด Ollama หรือดัชนีจริง"""
from unittest.mock import Mock, call

import pytest

import rag
from src import pipeline
from src.evaluation import retrieval_metrics
from src.generation import chat


def test_chat_reuses_rag_and_skips_benchmark(monkeypatch, capsys):
    model = Mock(cfg={"generation": {}})
    model.answer.return_value = {"answer": "Revenue [S1]", "citations": {
        "S1": {"chunk_id": "source-1"}, "S2": {"chunk_id": "source-2"}}}
    constructor, run, score = Mock(return_value=model), Mock(), Mock()
    monkeypatch.setattr(pipeline, "Rag", constructor)
    monkeypatch.setattr(pipeline, "cmd_run", run)
    monkeypatch.setattr(retrieval_metrics, "main", score)
    rewrite = Mock(return_value={"answer": "Microsoft revenue FY2024?"})
    monkeypatch.setattr(chat, "generate_answer", rewrite)
    monkeypatch.setattr("builtins.input", Mock(side_effect=[
        " ", "Apple revenue FY2024?", "How about Microsoft?", "/reset", "What about cash?", "exit"
    ]))
    rag.main(["sentence", "--chat"])
    constructor.assert_called_once()
    assert constructor.call_args.args[1] == "table_aware_sentence"
    assert constructor.call_args.kwargs == {"use_llm": True}
    assert model.answer.call_args_list == [
        call("Apple revenue FY2024?"), call("Microsoft revenue FY2024?"), call("What about cash?")
    ]
    rewrite.assert_called_once()
    output = capsys.readouterr().out
    assert "[S1] source-1" in output and "source-2" not in output
    run.assert_not_called()
    score.assert_not_called()


@pytest.mark.parametrize("stop", [EOFError, KeyboardInterrupt])
def test_chat_recovers_from_errors_and_exits(monkeypatch, capsys, stop):
    model = Mock(cfg={"generation": {}})
    model.answer.side_effect = [ValueError("too long"), {"error": "timeout"},
                                {"answer": "OK", "citations": {}}]
    monkeypatch.setattr(pipeline, "Rag", Mock(return_value=model))
    monkeypatch.setattr("builtins.input", Mock(side_effect=["long", "retry", "revenue?", stop]))
    rag.main(["naive", "--chat"])
    output = capsys.readouterr().out
    assert "too long" in output and "timeout" in output and "Qwen> OK" in output
