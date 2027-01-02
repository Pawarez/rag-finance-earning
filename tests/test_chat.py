"""ทดสอบโหมดสนทนาโดยไม่เปิด Ollama หรือดัชนีจริง"""
from unittest.mock import Mock, call

import pytest

import rag
from src.generation import chat


def test_chat_reuses_rag_and_skips_benchmark(monkeypatch, capsys):
    fake = {"cfg": {"generation": {}}}
    answer = Mock(return_value={"answer": "Revenue [S1]", "citations": {
        "S1": {"chunk_id": "source-1"}, "S2": {"chunk_id": "source-2"}}})
    load, run = Mock(return_value=fake), Mock()
    monkeypatch.setattr(rag, "load_rag", load)
    monkeypatch.setattr(chat, "answer", answer)
    monkeypatch.setattr(rag, "run_experiment", run)
    rewrite = Mock(return_value={"answer": "Microsoft revenue FY2024?"})
    monkeypatch.setattr(chat, "generate_answer", rewrite)
    monkeypatch.setattr("builtins.input", Mock(side_effect=[
        " ", "Apple revenue FY2024?", "How about Microsoft?", "/reset", "What about cash?", "exit"
    ]))
    rag.main(["chat", "--chunk-set", "sentence"])
    load.assert_called_once()
    assert load.call_args.args[0]["retrieval"]["chunk_set"] == "table_aware_sentence"
    assert answer.call_args_list == [
        call(fake, "Apple revenue FY2024?"), call(fake, "Microsoft revenue FY2024?"), call(fake, "What about cash?")
    ]
    rewrite.assert_called_once()
    output = capsys.readouterr().out
    assert "[S1] source-1" in output and "source-2" not in output
    run.assert_not_called()


@pytest.mark.parametrize("stop", [EOFError, KeyboardInterrupt])
def test_chat_recovers_from_errors_and_exits(monkeypatch, capsys, stop):
    answer = Mock(side_effect=[ValueError("too long"), {"error": "timeout"},
                               {"answer": "OK", "citations": {}}])
    monkeypatch.setattr(rag, "load_rag", Mock(return_value={"cfg": {"generation": {}}}))
    monkeypatch.setattr(chat, "answer", answer)
    monkeypatch.setattr("builtins.input", Mock(side_effect=["long", "retry", "revenue?", stop]))
    rag.main(["chat", "--chunk-set", "naive"])
    output = capsys.readouterr().out
    assert "too long" in output and "timeout" in output and "Qwen> OK" in output
