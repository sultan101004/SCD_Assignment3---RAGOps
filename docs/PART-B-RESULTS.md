Part B results: RAHBAR end-to-end evaluation

1. What was run

Date: 28 November 2026. Code under test: commit 7c6b79b on branch ammar/part-b-evaluation (the
evaluation code; no change to api/, indexer/ or the CI gate). Cluster: minikube (context
"minikube", Docker driver, Calico), namespace rahbar, three api replicas. Index: built fresh by
the indexer Job from the verified corpus (6 of 6 hashes matched the manifest), 187 chunks, index
id 20261128T183348Z-3ee440c9, collection "rahbar" (the ConfigMap default). This is not the
"rahbar-part-b-baseline" collection used for the earlier results, and the repo does not show how
that one was built, so the two sets of numbers are not directly comparable.

Models: llama3.2:3b for generation, nomic-embed-text for embeddings, both through Ollama 0.40.19
on the laptop. Ollama reported CPU-only inference (no GPU detected), so latencies below are CPU
latencies. top_k 5, relevance floor 0.70, chunk size 300 and overlap 40 (ConfigMap values).
Temperature: the live ConfigMap had 0.1; I patched the live ConfigMap to 0 and restarted the api
pods (k8s/base/configmap.yaml is unchanged). Temperature was 0 for both runs. The API sends no
seed to Ollama. Seed 42 was used for question order, typo noise and sampling in both runs; it
does not seed the model. Redis was flushed (FLUSHALL, reply OK) before each run, and no cache
HIT occurred in either run. Both runs used the identical sequence, with no re-indexing and no
setting changed between them.

Result files: eval/results/part-b-embedding-*, part-b-retrieval-*, part-b-e2e-*,
part-b-faithfulness-* (two of each, timestamps 183550Z to 185926Z), and
part-b-run-comparison-20261128T185937Z.md. Run 1 is e2e 20261128T184639Z, run 2 is
20261128T185821Z.

The CI gate in run_eval.py reports a failure in both runs ("recall@5 0.767 is more than 5% below
the baseline 1.000"). eval/baseline.json comes from the earlier 21-question set, so the failure
compares different question sets. I did not touch the gate or the baseline.

2. Retrieval, current 38-question golden set

Run on the live index, exact (source, physical page) matching, top 5.

                 clean    with seeded typos
recall@3         0.7500   0.6500
recall@5         0.7667   0.6833
MRR              0.6556   0.5861
nDCG@5           0.6759   0.5973

Recall@5 by type: ordinary 0.8095, hard 0.6667. The retrieval numbers were identical in run 1
and run 2.

Earlier numbers, from the OLD 30-question draft on collection rahbar-part-b-baseline (a different
question set, so this is not a before-and-after comparison): clean recall@3 0.7917, recall@5
0.8125, MRR 0.7014, nDCG@5 0.7224; with typos 0.7083, 0.75, 0.6354, 0.6505.

Page undercounting (verified for one rule only). The chunker tags a chunk with the page where it
starts (indexer/pipeline/chunk.py). Rule 4.25 (withdrawal deadline) starts on physical page 23 of
academic-rules-handbook-jun-2026.pdf, and "4.25" appears on no other page. The chunk that holds
it begins at rule 4.22 on page 22 and is tagged 22 (chunk id ...-0025 in the cluster index; my
offline reproduction gave ...-0024 because I stubbed OCR for the two image-only cover pages).
No chunk tagged 23 contains rule 4.25. So exact-page matching cannot count that chunk for the
questions whose gold page is 23 (b12, team-direct-01). Other gold pages that sit in a chunk
starting on an earlier page may be affected the same way; I checked only rule 4.25, so the size
of the undercount is unverified.

3. End-to-end (38 questions, real model)

                                          run 1     run 2
answers judged by the faithfulness judge  18        19
judge errors                              0         0
faithfulness rate (judge)                 0.3333    0.2632
citation_validity                         1.0       1.0
citation_page_accuracy                    0.5263    0.4762   (19 and 21 citations)
answers_with_all_citation_pages_correct   0.5       0.4737
abstention_correctness                    1.0       1.0      (8 of 8 must-abstain declined)
answer_rate_on_answerable                 0.6       0.6333
expect_hit_rate                           0.5833    0.5833   (24 questions have an expect string)
latency p50 / p95 (s, CPU)                16.71 / 34.52   13.93 / 28.56
cache HITs excluded from latency          0         0
flag_and_wording_disagree                 team-hard-01, b16   team-hard-01, b16

Caveats. The faithfulness judge is the same small model that writes the answers, so it is a weak
check; the only labels so far are mine (an AI) on 8 answers, and they disagree with the judge on 3 of 8 (section 7), so the judge's rate is probably too low.
expect_hit_rate is a literal substring check, so a correct answer in other words counts as a
miss. flag_and_wording_disagree recognises only the API's own canned decline wording: team-hard-01
is a real disagreement (see section 4), but b16 is a model-written decline ("The evidence does
not specify...") with the flag false, which is consistent in meaning, so b16 is a limitation of
the check and not a defect in the answer.

4. The two cases

Withdrawal question (team-direct-01, "What is the last date of course withdrawl?"). RAHBAR
answered correctly in both runs ("the last day of the makeup week of every semester") and cited
academic-rules-handbook-jun-2026.pdf, section "Withdrawal from a Course", page 22. The rule is on
page 23. The measure that catches it is citation_page_accuracy: citation_validity scores it as
valid (the citation matches a retrieved passage), and expect_hit_rate counts the answer as
correct. Cause established: the cited chunk starts at rule 4.22 on page 22, contains rule 4.25,
and the chunker tags a chunk with its starting page.

Credit-hour question (team-hard-01). RAHBAR answered "The fee for 1 credit hour is Rs. 12,000.
The maximum credits ... is not specified." with no citations, in both runs, with
answered_from_context false and a reply that is not the canned decline. The first half matches
the expected answer (Rs. 12,000 per credit hour); the second half agrees with the golden text
that the sources give no single credit-hour cap. The measure that catches it is
flag_and_wording_disagree (and it also shows in the citation counts). Cause established from the
code and the response: enforce_citations in api/app/services/grounding.py clears the citations
whenever answered_from_context is false, and the model set the flag false while still giving an
answer. Why the model set it false is not established. Retrieval for this question returned fee
page chunks (page 1) and pages 7, 18 and 10, and not page 9 of the handbook, which the golden
set lists as the second relevant page.

5. Run-to-run differences

Details are in eval/results/part-b-run-comparison-20261128T185937Z.md. Retrieval and abstention
are identical. Six questions differ in answer text: b07, b08, b12, b16, b20 and team-direct-01.
b07 and b20 changed from an "unverified answer" reply to a cited answer; b12 changed the other
way, from a correct cited answer (run 1) to an "unverified answer" reply (run 2). The cause is
not established: cache hits (none), temperature (0), retrieval (identical), question order
(same seed) and re-indexing (none) are ruled out, and I did not test whether the missing seed or
the runtime explains it. Aggregates moved by a few points (citation page accuracy -0.05, answer
rate +0.03); on 38 questions that size of movement is within what the model alone produces
between identical runs.

6. Embedding results

Model nomic-embed-text, 768 dimensions, document prefix "search_document: ". Pair separation (15
paraphrase and 15 unrelated pairs): mean cosine 0.8883 for paraphrases and 0.5013 for unrelated
pairs, a gap of 0.3870. Timing: 224.49 ms per chunk, warm, 32 chunks sampled with seed 42 from
the live collection in one batch (7183.6 ms total). Repeat-embedding check: the maximum
difference between repeated vectors was 0. Values are from run 1's file; run 2's file is in the
same folder.

7. Human steps, and what was done on instruction

Approval of the eight synthetic golden questions (b01, b03, b04, b05, b09, b12, b15, b18). Ammar
reviewed the evidence in eval/GOLDEN-REVIEW.md and asked me to enter the approval, because it
could not be entered from their side. I wrote human_review {"status": "approved", "reviewer":
"Ammar"} for those eight ids on that instruction. The audit now reports nothing remaining.

Hand labels for the 8 sampled answers (run 1, seed 42). On Ammar's instruction I labelled these
myself, so the labeller field reads "Claude (AI; not a human reviewer)". This is an AI check of
the judge, not independent human validation, and an assignment that requires human labels is
not satisfied by it. Method: for each answer I read the passages the answer was written from and
asked whether every claim is stated in them. I labelled seven supported and one unsupported
(team-hard-05: "No, you cannot pay all your degree fee in one go" is an inference; no passage
says it). Result of "faithfulness.py agree": 8 labelled, agreement 0.625 (5 of 8), Cohen's kappa
0.25, disagreeing ids b06, b21, b22. In all three the judge said "unsupported" and my label is
"supported": for b06 the judge flagged "3.50", which the Dean's List passage states; for b22 it
flagged "three terms in a row", which rule 5.6 states as three consecutive semesters; for b21 it
quoted refund-table text that the answer does not claim. With 8 labels the kappa is very
uncertain, and the labeller is a model reading the same text, so treat the faithfulness rates of
0.33 and 0.26 in section 3 as probably too low and not as measured model errors. A human
labeller can replace my labels in eval/results/faithfulness-labels.jsonl and rerun "agree".

Blockers

- Push to GitHub: pushes were refused (HTTP 403) during the work because the account had no
  write access. Access was granted afterwards and the branch was pushed in one go, so the commits
  were not pushed after each milestone as the brief asked.
- ragops-part-b.patch was not found on this machine, so the five patch items were
  reimplemented from the task description. Their code and tests are mine and may differ in
  detail from the original patch.

Decisions I made

- Rebuilt the five patch items myself (no patch file), as five separate commits authored by the
  configured git identity, with no tool attribution lines.
- Used Python 3.14 with unpinned packages for the scripts, because the pinned requirements do
  not build on 3.14 and 3.12 is not installed. Tests and evaluation scripts ran on that.
- No make: ran the Makefile steps by hand. Installed Ollama and minikube with winget; Docker
  Desktop was already present. Images were built locally with the tag dev.
- Reused no existing cluster (none existed) and built the index fresh into the default
  collection "rahbar".
- Redirected run_eval.py's --out to a scratch file so the tracked eval/results.json was not
  overwritten.
- For the offline chunker check only, replaced OCR with an empty string (tesseract is not
  installed); it does not affect pages 22 to 24.
- Judge settings: faithfulness judge uses passages at or above the 0.70 floor, temperature 0,
  seed 42; the labelling sheet leaves the judge's verdict out to avoid anchoring the reviewer.
