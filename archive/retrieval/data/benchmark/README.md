# Mock benchmark

`questions.jsonl` contains query inputs, stable IDs, categories and the synthetic label. Pass only the question text to retrieval and generation.

`ground_truth.jsonl` is evaluation-only and joins questions by `question_id`. `relevant_chunk_ids` identifies binary-relevant chunks; `required_chunk_ids` contains all evidence necessary for a complete answer in these fixtures. `expected_answer` specifies a numerical value, unit, and absolute tolerance in that unit. For unanswerable items it is null and both evidence lists are empty.

The 20 chunks and 13 questions (10 answerable, 3 unanswerable) are synthetic smoke-test fixtures. A teammate-reviewed benchmark based on parsed real filings will replace these fixtures in research runs.
