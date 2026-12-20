# Financial RAG Senior Project Handoff

The product is a web app that turns a natural-language question into an equity research article with charts, tables, and citations. The target demo compares NVIDIA (NVDA) and AMD (AMD) as long-term investments using comparable financial metrics, dated valuation data, and recent material news. The research tests how financial table representation and context selection affect the accuracy and efficiency of a small pre-trained LLM.

## Current terminal prototype

[`financial_rag_demo.py`](financial_rag_demo.py) uses Qwen 3.5 through Ollama (`qwen3.5:2b-q4_K_M`). The bundled Microsoft facts are a small knowledge base with verified figures and SEC fact IDs. They simulate completed data extraction so the next work can focus on retrieval, question interpretation, and evidence presentation. The optional `--filing` flag reads locally supplied Inline XBRL HTML.

- The four-question benchmark compares question-only Qwen with Qwen given the top three BM25 results. It grades the numeric answer and cited fact and records input tokens.
- `--revenue-growth` runs a fixed FY2023 to FY2024 lookup and calculation. The terminal run returned **$211,915 million** and **$245,122 million**, a growth rate of **15.67%**, and an SEC link for each input.
- `--question` takes natural-language input. Qwen returns an operation, metric, and fiscal years. Python looks up the facts, calculates growth if requested, and prints the answer and citations. The mode covers Microsoft FY2023 and FY2024 for revenue, operating income, and operating cash flow.
- The question path was verified with simulated Ollama responses for growth, lookup, missing data, and unsupported questions. Live Qwen parsing still needs verification in the user's terminal because the local Ollama endpoint was inaccessible during development. Comparative benchmark scores are pending.

## Resume here

1. With Ollama running, test the typed-question path from the project directory.

   ```bash
   python3 financial_rag_demo.py --question "By what percentage did Microsoft's revenue grow from FY2023 to FY2024?"
   ```

   Expect a `yoy_growth` plan for `revenue` and `[2023, 2024]`, then `Revenue growth: 15.67%` and two SEC links.

2. Add one short cited paragraph. After Python calculates the answer, pass the original question, retrieved values, evidence IDs, and calculated result to Qwen in a second prompt. Print that augmented prompt so the demo shows what evidence Qwen receives. Qwen writes the paragraph, and Python can resolve evidence IDs to SEC URLs. The current JSON plan is sufficient to dispatch the Python calculation.
3. Run the evidence-format pilot on the four existing questions. Give the same Qwen model the same facts and evidence IDs as a Markdown table and as compact labeled lines. Record numeric accuracy, citation correctness, input tokens, and latency. In a separate comparison, hold the format fixed and compare a full table with selected rows.
4. Build one cited NVDA-versus-AMD financial section using prepared facts. Feed the same verified values to the chart, table, and prose. Add valuation and news when the financial comparison works. Freeze dated evidence snapshots for repeatable article evaluations.

## Planned benchmark

| Experiment | Method |
| --- | --- |
| A | Small LLM only |
| B | Small LLM with direct document input |
| C | Small LLM with standard RAG |
| D | Small LLM with the proposed Financial RAG |
| E | One specified GPT or Claude model with the same direct document input as B |

The existing script is a pilot for A and C. D will combine structured financial evidence and Python calculation. Use the controlled format and context-selection tests to identify the effects of each change separately from the end-to-end B through E comparisons.

Track end-to-end latency, cost per query, input tokens, unsupported claim rate, financial accuracy, and peak local RAM or VRAM. For article evaluation, check each numeric claim against its sources and evaluate the investment conclusion based on its evidence, assumptions, and risks. Keep the small model and evaluation inputs consistent across A through D.
