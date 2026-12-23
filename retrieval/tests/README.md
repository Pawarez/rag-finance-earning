# Tests to implement during the learning stages

- Stage 01–02: embedding shape, finite values, normalization, JSONL validation and truncation warnings.
- Stage 03: same, orthogonal, opposite, zero and mismatched vector cases.
- Stage 04–05: duplicate IDs, persistence, exact metadata round trip, ranking and K bounds.
- Stage 06: hand-computed ranking metrics, multiple evidence IDs and unanswerable handling.
- Stage 07–08: evidence mapping, context budgets, response schema, citation validation and mocked Ollama errors.
- Stage 09–10: RRF, filters and reranking.

Each implementation stage should introduce its own focused tests. The initial scaffold includes a fixture integrity test only.
