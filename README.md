# RAHBAR RAGOps · SCD Assignment 03

[![cd](https://github.com/sultan101004/SCD_Assignment3---RAGOps/actions/workflows/cd.yml/badge.svg?branch=main)](https://github.com/sultan101004/SCD_Assignment3---RAGOps/actions/workflows/cd.yml)

A 5th-semester student wants to know whether they can register for a course after failing its
prerequisite, how long they have to withdraw, or what CGPA keeps them off academic warning. The
answers exist in FAST-NUCES PDFs, but an older 2023 version of the same rules is still online, one
of the PDFs is a scan with no text layer, and a general-purpose chatbot answers fluently about some
other university. **RAHBAR** answers only from the university's own documents, cites the clause it
used, prefers the current version, and says "the documents do not cover this" instead of
inventing an answer. It runs on Kubernetes: an indexer Job builds the vector index, and a
3-replica API reads it.

![RAHBAR chat UI](docs/evidence/ui-screenshot.jpg)

## Architecture

```mermaid
flowchart LR
  user([User]) --> ing[Ingress rahbar.local]
  ing -- "/" --> ui[ui · nginx]
  ing -- "/api" --> api[api ×3 · HPA 3-8]
  api -- reads --> chroma[(chroma StatefulSet + PVC)]
  api -- cache --> redis[(redis + PVC)]
  idx[indexer Job / CronJob] -- the only writer --> chroma
  api -- generate/embed --> ollama[Ollama on the laptop]
  idx -- embed --> ollama
```

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The central decision, that indexing is a
Job and the API only reads, is [ADR 0001](docs/adr/0001-indexer-as-job.md).

## From a clean clone to an answered question

Prerequisites: Docker, minikube, kubectl, Python 3.12, `make`, and Ollama on the laptop.
Docker needs about 6 GB of memory; in Docker Desktop, set Settings → Resources → Memory.

```bash
git clone https://github.com/sultan101004/SCD_Assignment3---RAGOps.git rahbar-ragops && cd rahbar-ragops
make install                                  # .venv with api, indexer and dev dependencies

# 1. Ollama on the laptop, listening on all interfaces (the cluster reaches it)
OLLAMA_HOST=0.0.0.0 ollama serve &            # leave running
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 2. The corpus: public FAST-NUCES documents, fetched, never committed
make fetch                                    # corpus/raw/ + MANIFEST.md checksums
python corpus/fetch.py --verify

# 3. Cluster with Calico (so NetworkPolicy is enforced), metrics-server and ingress
make cluster

# 4. Images, built locally and loaded into minikube
make images

# 5. Apply, in this order (kustomize puts the Namespace first)
make apply
# only for LLM_PROVIDER=hosted:  export LLM_API_KEY=...; make secret

# 6. Put the documents on the corpus PVC; the indexer Job is waiting for them
make corpus-load
kubectl wait --for=condition=complete job/indexer -n rahbar --timeout=30m
kubectl logs job/indexer -n rahbar | tail -3

# 7. The api pods become READY once the index exists and the embedding pin matches
kubectl rollout status deployment/api -n rahbar
echo "$(minikube ip) rahbar.local" | sudo tee -a /etc/hosts
make ask Q="What minimum CGPA does an undergraduate need to avoid academic warning?"
make ask Q="How do I apply for a hostel room?"     # declines: not in the corpus
kubectl delete pod -n rahbar -l app=api --wait=false && make ask Q="What is the deadline to withdraw from a course?"
```

`make up` runs steps 3 to 7 in one go.

**minikube on Docker Desktop, or a laptop with little RAM** (how we ran it, see
`docs/evidence/minikube/`): use `make apply OVERLAY=dev-docker-desktop`. It points
Ollama at `host.docker.internal` and generates through the hosted provider:
create the Secret first with
`kubectl create secret generic rahbar-secret -n rahbar --from-env-file ~/.config/rahbar/groq.env`.
Docker Desktop hides the minikube IP, so reach the Ingress with
`kubectl port-forward -n ingress-nginx svc/ingress-nginx-controller 8080:80` and
`curl -H "Host: rahbar.local" localhost:8080/...`. Open `http://rahbar.local` for the chat UI.

### Change settings

- **Deployment.** Set `PROFILE`, `KUBE_CONTEXT`, `NS`, `HOST`, `TAG`, or `OVERLAY`
  when calling Make. The renderer resolves the configured Ollama hostname from the
  Minikube node and allows only its address and port in the NetworkPolicies. Pass
  `OLLAMA_URL` for a different endpoint or `OLLAMA_IP` for an explicit egress address.
  For a registry deployment, run `make apply OVERLAY=prod IMAGE_PREFIX=<registry>/<owner>/<repo> TAG=<commit-sha>`.
- **Pipeline.** The [ConfigMap](k8s/base/configmap.yaml) holds retrieval, cache, model, OCR,
  batching, and verification settings. Set `EMBED_QUERY_PREFIX` and
  `EMBED_DOCUMENT_PREFIX` together when the selected embedding model needs custom
  prefixes. Set `CORPUS_LABEL` and `CORPUS_CONTACT` when serving a different corpus.
  Start new Jobs and restart the API Deployment after changing environment settings.
- **Data and evaluation.** Use `corpus/fetch.py --sources ... --raw ... --manifest ...`
  for a custom source list and storage paths. Use `eval/run_eval.py --gate-config ...`
  to select thresholds, or `eval/tune_retrieval.py --help` to choose retrieval depths,
  query pairs, or cache cutoffs.

**Re-index with no redeploy:** `kubectl create job --from=cronjob/reindex manual-reindex-1 -n rahbar`.
The new index is built beside the live one and swapped in; the semantic cache follows the new
`index_id`.

### Assignment 03 ingestion verification

Run `make fetch` before loading a corpus prepared with Assignment 02. This refreshes
`_index.json` with the expected page counts from `corpus/sources.yaml`, reusing files
already downloaded. Verification checks extracted text quality and compares the
actual page count against the declared count. It also checks the source, title, and
date or version. Markdown fixtures declare the same fields in their front matter.

Exact duplicates have the same SHA-256 hash. The first eligible file in manifest
order (filename order for Markdown fixtures) is kept. The report records the hash
and names the original when it quarantines a later copy.

For near-duplicates, the Job compares document samples with the same embedding
model used for indexing. `NEAR_DUPLICATE_THRESHOLD` sets the cosine similarity
cutoff (default 0.97). Editions that share a `doc_id` are compared by their
numeric version or date. A verified newer edition takes precedence, and the
previous edition moves to `/corpus/_ingestion/archive/`.

Find the report path in `kubectl logs job/indexer -n rahbar`. Each run writes a
`report.json` under `/corpus/_ingestion/verification/` on the corpus volume, with
pass/fail and a reason for each check. Rejected files move under
`/corpus/_ingestion/quarantine/` before chunking.

For a fresh Assignment 03 demo namespace with the manifests and images from the
quick start, use these synthetic snapshots in place of the public corpus:

```bash
python3 corpus/make_verification_batches.py corpus/raw/verification-demo
make corpus-load CORPUS_PATH=corpus/raw/verification-demo/batch-a
kubectl wait --for=condition=complete job/indexer -n rahbar --timeout=10m
kubectl logs job/indexer -n rahbar
make corpus-load CORPUS_PATH=corpus/raw/verification-demo/batch-a-and-b
kubectl create job --from=cronjob/reindex verification-batch-b -n rahbar
kubectl wait --for=condition=complete job/verification-batch-b -n rahbar --timeout=10m
kubectl logs job/verification-batch-b -n rahbar
```

Batch B adds ten files. The document with the harmless instruction is deliberately
eligible for indexing so it can exercise the query-time guardrail in Part D.

Run `make index` again with the same corpus and settings to exercise the unchanged
path. The Job compares the current corpus fingerprint with the receipt stored on the
live Chroma collection. When they match, it keeps that collection and records
`chunks_embedded=0` and the reused chunk count. The new verification report links to
the previous run. When a document changes, the Job embeds that document's new
chunks and reads the other vectors already stored in Chroma. The Job assembles the
next searchable index in a staging collection before switching to it. A deleted
document contributes zero chunks to the next index. The first run after upgrading
an older collection rebuilds its chunks once to record per-document fingerprints.

Use `make test-live OLLAMA_URL=http://127.0.0.1:11434` to run the pipeline tests
with embeddings from the configured Ollama model. For evidence from actual
Kubernetes Jobs and Chroma, run the following with a fresh indexer image already
loaded in the selected cluster and an Ollama URL reachable from its pods:

```bash
python scripts/evidence/part-a2.py --context "$KUBE_CONTEXT" --image "rahbar-indexer:$TAG" \
  --ollama-url "$OLLAMA_URL" --out eval/results/part-a-edit-delete-kubernetes.json
```

### Restore an archived edition

Run a new ingestion Job from the existing CronJob template and set the indexer
container arguments to `["--restore-doc", "<doc-id>", "<version>"]`. Keep the
archived edition's declaration in `_index.json` when using a manifest. The Job
checks the archived file against its recorded SHA-256, copies it back to the
corpus, and makes it the selected edition. The displaced edition is archived.
The selection persists for subsequent ingestion runs on the same corpus volume.
Use the same command with another archived version to switch again.

To reproduce the controlled Week 12 to Week 10 example on Kubernetes:

```bash
python scripts/evidence/part-a2.py --case rollback --context "$KUBE_CONTEXT" \
  --image "rahbar-indexer:$TAG" --ollama-url "$OLLAMA_URL" \
  --out eval/results/part-a-rollback-kubernetes.json
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/ask` | `{"question": "..."}` (3-500 chars) → answer, citations, `answered_from_context`, confidence, retrieved passages with scores; `X-Request-ID` echoed, `X-Cache: HIT/MISS` |
| GET | `/healthz` | Liveness: the process is alive. Touches nothing else. |
| GET | `/readyz` | Readiness: Chroma reachable, collection non-empty, embedding model matches `EMBED_MODEL`, Redis reachable; 503 naming the failed check otherwise |
| GET | `/metrics` | Prometheus: requests, latency, retrieval and generation latency, cache hits, abstentions, fallbacks, tokens in/out |

## Part B evaluation

The Assignment 03 [golden set](eval/golden.jsonl) uses one JSON question per line.
Each answerable question lists the source filename and physical page number.
Web pages count as page 1. For a question that needs two pages, include both
references. For a question the corpus cannot answer, use `"must_abstain": true`
and an empty `"relevant"` list.

Use `"author": "human"` only for questions actually written by a team member.
Once a team member checks a synthetic question and its source pages, they can
record `"human_review": {"status": "approved", "reviewer": "<name>"}`. The audit
reports remaining requirements:

```bash
python eval/run_eval.py --audit-golden --golden eval/golden.jsonl
```

Run the embedding module check to compare [paraphrase and unrelated pairs](eval/embedding_pairs.jsonl),
time actual indexed chunks, and re-embed the same chunk twice through separate Ollama requests:

```bash
python eval/embedding_eval.py --timing-collection rahbar-part-b-baseline --seed 42
```

This command uses the indexer's embedding model, document prefix, and batch size.
The reported milliseconds per chunk are the elapsed time for a warm batch divided
by its chunk count. Without `--timing-collection`, it times the pair texts instead.

Run the retrieval check from an environment that can reach the configured
Chroma collection and Ollama endpoint (for example, from the API image). It
compares the clean questions against the same questions with seeded typos and writes
recall@3, recall@5, MRR, and nDCG@5 to a timestamped file:

```bash
CHROMA_COLLECTION=rahbar-part-b-baseline python eval/retrieval_eval.py --seed 42
```

<<<<<<< HEAD
### End-to-end evaluation

`run_eval.py` sends every golden question to the running API and scores the answers. It
needs real Ollama and Chroma behind the API; do not use the stub provider for assignment
evidence. Set `TEMPERATURE: "0"` in the live ConfigMap and restart the api pods first, and
flush Redis (`kubectl exec -n rahbar deploy/redis -- redis-cli FLUSHALL`) so a repeat run is
not served from the semantic cache.

```bash
python eval/run_eval.py --api http://<ingress> --host rahbar.local   --golden eval/golden.jsonl --seed 42 --results-dir eval/results --request-timeout 300
CHROMA_HOST=localhost CHROMA_PORT=8001 CHROMA_COLLECTION=<collection> python eval/faithfulness.py judge --run eval/results/part-b-e2e-<UTC>.json   --model llama3.2:3b --ollama-url http://localhost:11434 --floor 0.70 --seed 42
```

What is reported, besides recall, MRR and nDCG:

- `citation_validity`: the citation matches a passage that was retrieved for that request.
- `citation_page_accuracy` and `answers_with_all_citation_pages_correct`: the cited
  (source, page) is one of the golden pages. This is a separate measure: a citation can be
  valid and still name the wrong page.
- `flag_and_wording_disagree`: ids where `answered_from_context` and the reply's wording
  disagree (a canned "could not find" reply with the flag true, or a real answer with the
  flag false). It recognises only the API's own canned wording.
- `latency_p50_s`, `latency_p95_s`: nearest-rank percentiles; semantic-cache HITs (the
  `X-Cache` header) are left out and counted in `cache_hits_excluded_from_latency`.
- `expect_hit_rate` is a literal substring check, so a correct answer in other words counts
  as a miss.
- `--seed` shuffles the question order and is recorded; it does not seed the model.
  `faithfulness.py` has the subcommands `judge`, `sheet` (a sample for hand labelling) and
  `agree` (agreement and kappa against the hand labels).
=======
For the end-to-end check, run an isolated Ollama-backed API with `EVAL_MODE=true`,
`LLM_SEED=42`, and `QUERY_EMBED_CACHE_SIZE=0`. Evaluation mode bypasses the
semantic answer cache and includes the selected evidence IDs on each response.
Point the evaluator at the same Chroma collection as that API:

```bash
CHROMA_COLLECTION=rahbar-part-b-baseline python eval/answer_eval.py \
  --api "$RAHBAR_API_URL" --judge-model llama3.2:3b --seed 42
```

The report measures answer faithfulness against the evidence sent to the model,
abstention correctness, citation agreement with golden pages, and response
latency (p50 and p95). It also reports citation agreement with retrieved chunk
metadata so we can spot page-label errors. A generation failure does not count
as a correct abstention.

Use `--include-context` for a team review packet. Each reviewer can record
`{"response_sha256": "<hash from the result>", "faithful": true, "reviewer": "<name>"}`
in a JSONL file, using `false` for unsupported answers. Run
`python eval/answer_eval.py --rescore <run.json> --human-labels <labels.jsonl>`
to compare those labels with the judge without sending the questions again.
Review at least eight judged answers.

To run all three checks twice on the same baseline, use the same API evaluation
settings as above and point the suite at its Chroma collection. Set `OLLAMA_URL`,
`CHROMA_HOST`, and `CHROMA_PORT` for the environment running the suite.

```bash
python eval/part_b_suite.py --api "$RAHBAR_API_URL" \
  --collection rahbar-part-b-baseline --judge-model llama3.2:3b --seed 42
```

The command prints run 1, run 2, and their difference for every metric. It saves
each check's detailed results and `summary.json` in a timestamped directory
under `eval/results/`. The suite checks that both runs used the same Chroma
index and input files. Use `--include-context` for a local answer review or
`--human-labels` to include completed reviews in the scores.
To resume after an interruption, pass `--run-dir` with the result directory
printed at startup and repeat the original arguments. Use the same writable
volume across Kubernetes Job retries. Each completed question is saved before
the next question starts.

## Part C prompt experiment

The API reads `PROMPT_VARIANT` from its environment. Use `baseline` for the
original prompt or `claim-check` for the candidate. The candidate asks the model
to identify which bound the question requests and copy the citation of the passage
that supports each claim. The `claim-source-check` revision asks the model to
name its supporting block and keep the citations consistent with that block.
Compare the variants with the same corpus index,
retrieval settings, model, seed, and golden set. Use `EVAL_MODE=true` and
`QUERY_EMBED_CACHE_SIZE=0` on both evaluation APIs.

```bash
python eval/part_b_suite.py --api "$RAHBAR_CANDIDATE_API_URL" \
  --collection "$CHROMA_COLLECTION" --judge-model "$LLM_MODEL" --seed 42 \
  --prompt-variant claim-check --run-dir "$CANDIDATE_DIR"

python eval/release_gate.py --baseline "$BASELINE_DIR/summary.json" \
  --candidate "$CANDIDATE_DIR/summary.json" --out "$CANDIDATE_DIR/gate.json"
```

The gate checks each repetition against its baseline and saves the measurements
and limits. It exits 1 on a failed check. The configured recall budget is two
percentage points. The candidate must preserve citation validity, abstention
correctness and the number of factual answers judged. Faithfulness must reach
90%. The 180-second p95 limit gives the local CPU run room above the first
baseline's 143-second p95. The golden pages define the citation metric.
>>>>>>> origin/main

## Assignment 02 baseline results (21 questions, `eval/results.json`)

Measured on 8 Nov 2026 against the local stack (llama3.2:3b on CPU, nomic-embed-text, top_k 5, floor 0.70):

| Metric | Value |
| --- | --- |
| recall@3 / recall@5 | 0.9412 / 1.0 |
| recall@5 by type | ordinary 1.0 · version 1.0 · exact 1.0 · injection 1.0 |
| citation validity | 100% (13 citations) |
| abstention correctness (must-abstain) | 100% |
| answered, of answerable questions | 71% (declined: q02, q06, q11, q14, q20) |
| answer contains the expected fact | 62% |

Retrieval is solid; the small local model was the weak stage (it sometimes declined when the
evidence was there). The same pipeline with a hosted model, `LLM_PROVIDER=hosted` on Groq's
free tier (`openai/gpt-oss-120b`), answered **17/17** answerable questions in 1-2 s, all correct by
manual review, with 100% citation validity and 100% abstention (`eval/results-hosted.json`,
`eval/MANUAL-REVIEW.md`). Greetings and content-free inputs ("hey", "what?") get a usage hint
instead of a search (`api/app/services/smalltalk.py`).

The existing CI gate reads [eval/gate.yaml](eval/gate.yaml) and compares recall@5 with
the selected baseline. It also checks abstention correctness and citation validity.
CI runs it on kind using the fixture corpus.

## Repository

| Path | What |
| --- | --- |
| `api/` | FastAPI service: retrieval, cache, grounding, providers (`stub`, `ollama-*`, `hosted`) |
| `indexer/` | The Job image: extract (OCR), clean, chunk, embed, store |
| `ui/` | nginx serving the chat page |
| `k8s/base`, `k8s/overlays/{dev,prod,ci}` | Kustomize manifests; `k8s/tools/corpus-loader.yaml` |
| `corpus/` | `sources.yaml`, `fetch.py`, `MANIFEST.md` (URLs + SHA-256), never the PDFs |
| `eval/` | `golden.yaml`, `run_eval.py`, `tune_retrieval.py`, `baseline.json`, `results.json`, `fixtures/` |
| `docs/` | CORPUS, PIPELINE, FAILURE-ANALYSIS, ENGINEERING-NOTES, ARCHITECTURE, AI-USAGE, ADRs, evidence |
| `.github/workflows/` | `ci.yml` (lint, test, kubeconform, build, trivy, e2e-eval), `cd.yml` (test, build-push by SHA, deploy) |

**Secrets:** none in Git. `*secret*.yaml` is gitignored, `k8s/base/secret.placeholder.yaml` holds
`REPLACE_ME` and is not in the kustomization, and the real Secret is created with
`kubectl create secret generic rahbar-secret -n rahbar --from-literal=LLM_API_KEY="$LLM_API_KEY"`.
Base64 is encoding, not encryption.

**Images:** CD publishes to the GitHub Container Registry using the lowercase
repository path, component name, and commit SHA. It authenticates with the run's
short-lived `GITHUB_TOKEN`.

**Corpus:** we commit `corpus/MANIFEST.md` with each URL and SHA-256 plus `corpus/fetch.py`, not
the documents. See [docs/CORPUS.md](docs/CORPUS.md).

**AI use** is disclosed in [docs/AI-USAGE.md](docs/AI-USAGE.md). Embeddings are served by the same
Ollama host as generation (`nomic-embed-text`), pinned in the ConfigMap.
