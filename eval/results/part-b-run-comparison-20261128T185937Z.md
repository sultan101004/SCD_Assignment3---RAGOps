# Run comparison: part-b-e2e-20261128T184639Z.json and part-b-e2e-20261128T185821Z.json

Seeds: 42 and 42. Questions: 38 and 38.

## Aggregate metrics

| metric | run 1 | run 2 | difference |
| --- | --- | --- | --- |
| recall@3 | 0.75 | 0.75 | +0 |
| recall@5 | 0.7667 | 0.7667 | +0 |
| mrr | 0.6556 | 0.6556 | +0 |
| ndcg@5 | 0.6759 | 0.6759 | +0 |
| citation_validity | 1.0 | 1.0 | +0 |
| citation_page_accuracy | 0.5263 | 0.4762 | -0.0501 |
| answers_with_all_citation_pages_correct | 0.5 | 0.4737 | -0.0263 |
| abstention_correctness | 1.0 | 1.0 | +0 |
| answer_rate_on_answerable | 0.6 | 0.6333 | +0.0333 |
| expect_hit_rate | 0.5833 | 0.5833 | +0 |
| latency_p50_s | 16.71 | 13.93 | -2.78 |
| latency_p95_s | 34.52 | 28.56 | -5.96 |
| cache_hits_excluded_from_latency | 0 | 0 | +0 |
| citations_total | 19 | 21 | +2 |
| flag_and_wording_disagree | ['team-hard-01', 'b16'] | ['team-hard-01', 'b16'] | same |

## Questions that differ (6)

| id | what differs | cache (run 1, run 2) | run 1 answer | run 2 answer |
| --- | --- | --- | --- | --- |
| b07 | answer text, answered_from_context, citations, citation page correctness | ('MISS', 'MISS') | I found related passages, but I could not produce an answer whose sources I can verify,... | Within seven days of the result announcement. |
| b08 | answer text | ('MISS', 'MISS') | A student may request freezing of his/her admission for up to 2 semesters [source / sec... | A student may request freezing of his/her admission for up to 2 semesters along with pr... |
| b12 | answer text, answered_from_context, citations, citation page correctness | ('MISS', 'MISS') | The deadline to withdraw from a course is the last day of the makeup week of every seme... | I found related passages, but I could not produce an answer whose sources I can verify,... |
| b16 | answer text | ('MISS', 'MISS') | The evidence does not specify a minimum completed credit hours for the Rector's List ru... | The evidence does not specify the minimum completed credit hours for the Rector's List ... |
| b20 | answer text, answered_from_context, citations, citation page correctness | ('MISS', 'MISS') | I found related passages, but I could not produce an answer whose sources I can verify,... | 3.50 [prospectus-2026-academic-rules-and-regulations.pdf, section 8], 4.00 [prospectus-... |
| team-direct-01 | answer text | ('MISS', 'MISS') | The last day of course withdrawal is the last day of the makeup week of every semester.... | The last day of the makeup week of every semester.[1/4.25] |

## Causes

Ruled out by evidence:

- Semantic cache: `cache_hits_excluded_from_latency` is 0 in both runs and every differing question shows MISS in both runs. Redis was flushed before each run.
- Temperature: the api pods report TEMPERATURE=0 (checked after the restart), and `api/app/providers/llm/ollama.py` passes it in the Ollama options.
- Retrieval: recall@3, recall@5, MRR and nDCG@5 are identical in both runs.
- Question order: both runs used seed 42.
- Index: no re-indexing between the runs.

Cause not established, for each of the six questions that differ (b07, b08, b12, b16, b20,
team-direct-01): the model gave different text for the same question and the same retrieved
passages at temperature 0. The API sends no seed to Ollama, and I did not test whether that, the
model runtime, or something else explains it. Two of the changes matter for scoring: b07 and b20
flipped between an unverified-answer reply and a cited answer, and b12 flipped from a correct
cited answer (run 1) to an unverified-answer reply (run 2). So the answer rate and citation page
accuracy move by a few points between identical runs; differences of that size on 38 questions
are not evidence of a real change.
