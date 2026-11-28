"""Offline stage tests and opt-in pipeline tests that call a real Ollama model."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import httpx
import pytest

from pipeline import embed as embed_mod
from pipeline.chunk import chunk, heading_of, to_blocks
from pipeline.clean import clean, clean_text, repeating_lines
from pipeline.config import get_settings
from pipeline.extract import column_splits, extract, html_to_text, table_to_rows
from pipeline.models import Document, Page
from pipeline.run import discover, run_pipeline, verify_inputs
from pipeline.store import store
from tests.test_starter_dummy import FakeClient

FIXTURES = Path(__file__).resolve().parents[2] / "eval" / "fixtures"
needs_ollama = pytest.mark.skipif(
    os.environ.get("RAHBAR_LIVE_TESTS") != "1",
    reason="Set RAHBAR_LIVE_TESTS=1 and OLLAMA_URL to run against a real Ollama model",
)


# --------------------------------------------------------------------------- extract
def test_extract_markdown_strips_front_matter() -> None:
    doc = extract(str(FIXTURES / "academic-rules-2026.md"), "2026", False)
    assert doc.source == "academic-rules-2026.md"
    assert not doc.pages[0].text.startswith("---")
    assert "## 1. Attendance" in doc.pages[0].text


def test_html_tables_become_pipe_rows_and_menus_are_dropped() -> None:
    markup = """<html><nav><a>Home</a><a>Admissions</a></nav><body>
      <h2>Tuition Fee</h2><p>Per credit hour:</p>
      <table><tr><th>Program</th><th>Fee</th></tr><tr><td>BS</td><td>Rs. 12,000</td></tr></table>
      <script>var x = 1;</script></body></html>"""
    text = html_to_text(markup)
    assert text.startswith("## Tuition Fee")
    assert "| BS | Rs. 12,000 |" in text
    assert "Home" not in text and "var x" not in text


def test_table_rows_are_dewrapped() -> None:
    assert table_to_rows([["Late\nRegistration", "Rs. 5,000"], [None, None]]) == \
        "| Late Registration | Rs. 5,000 |"


def test_column_splits_finds_the_gutter_of_a_two_column_page() -> None:
    left = [(50.0 + i % 150, 55.0 + i % 150) for i in range(300)]
    right = [(320.0 + i % 150, 325.0 + i % 150) for i in range(300)]
    splits = column_splits(left + right, 520.0)
    assert len(splits) == 1 and 205 < splits[0] < 320


def test_single_column_page_is_not_split() -> None:
    xs = [(float(x), float(x) + 5) for x in range(40, 480, 2)] * 3
    assert column_splits(xs, 520.0) == []


# --------------------------------------------------------------------------- clean
def test_repeating_headers_and_page_numbers_are_removed_but_clauses_kept() -> None:
    pages = [Page("h.pdf", n, f"NATIONAL UNIVERSITY OF SCIENCES\n1.{n} Rule number {n}.\n"
                              f"Student Handbook 2026 {n}\n{n}") for n in range(1, 6)]
    drop = repeating_lines(pages)
    cleaned = clean_text(pages[2].text, drop)
    assert "NATIONAL UNIVERSITY" not in cleaned
    assert "Student Handbook" not in cleaned
    assert "1.3 Rule number 3." in cleaned
    assert not cleaned.endswith("\n3")


def test_clean_fixes_ligatures_hyphenation_and_letter_spacing() -> None:
    assert clean_text("the ﬁnal regis-\ntration of c o u r s e") == \
        "the final registration of course"


def test_clean_keeps_metadata() -> None:
    doc = Document("a.md", "2023", True, [Page("a.md", 1, "text")])
    out = clean(doc)
    assert (out.doc_version, out.superseded) == ("2023", True)


# --------------------------------------------------------------------------- chunk
@pytest.mark.parametrize("line,expected", [
    ("## 2. Academic warning", "2. Academic warning"),
    ("2. Grading and GPA Calculations", "2. Grading and GPA Calculations"),
    ("XII. Policy on Generative AI Based Tools", "XII. Policy on Generative AI Based Tools"),
    ("Attendance Requirements", "Attendance Requirements"),
    ("New Admissions 8", "New Admissions"),
    ("7. Students will show tolerance, understanding, and respect for", None),
    ("1.21 Students are required to maintain 100% attendance.", None),
    ("| Grade | Points |", None),
    ("the Head of Department to", None),
    ("• FAST Music Society", None),
])
def test_heading_detection(line: str, expected: str | None) -> None:
    assert heading_of(line) == expected


def test_wrapped_line_is_not_a_heading() -> None:
    assert heading_of("Average (SGPA) and the Cumulative Grade", after_break=False) is None


def _fixture_doc(name: str) -> Document:
    path = FIXTURES / name
    metadata = dict(discover(str(FIXTURES)))[path]
    return clean(extract(str(path), str(metadata["doc_version"]),
                         metadata["superseded"] == "true"))


def test_chunks_follow_sections_and_carry_metadata() -> None:
    chunks = chunk(_fixture_doc("academic-rules-2023.md"), 300, 40)
    sections = [c.section for c in chunks]
    assert "2. Academic warning" in sections
    for c in chunks:
        assert c.metadata().keys() == {"source", "section", "page", "doc_version", "superseded"}
        assert c.superseded is True and c.doc_version == "2023"
        assert c.text.startswith(c.section)


def test_a_definition_is_not_cut_in_half_when_it_fits() -> None:
    definition = "Plagiarism means " + " ".join(f"word{i}" for i in range(120)) + "."
    doc = Document("d.md", "1", False, [Page("d.md", 1, f"## Definitions\n\n{definition}")])
    chunks = chunk(doc, 300, 40)
    assert len(chunks) == 1 and definition in chunks[0].text


def test_long_sections_split_with_overlap() -> None:
    sentences = " ".join(f"Sentence {i} has exactly six words." for i in range(60))
    doc = Document("d.md", "1", False, [Page("d.md", 1, f"## Long\n\n{sentences}")])
    chunks = chunk(doc, 100, 20)
    assert len(chunks) > 3
    for c in chunks:
        assert len(c.text.split()) <= 100 + 20 + 2      # size + overlap + heading
    first_tail = chunks[0].text.split()[-20:]
    assert " ".join(first_tail) in chunks[1].text      # the overlap is really shared


def test_chunk_ids_are_stable() -> None:
    doc = _fixture_doc("fees-2026.md")
    assert [c.id for c in chunk(doc, 300, 40)] == [c.id for c in chunk(doc, 300, 40)]


def test_chunk_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        chunk(Document("x", "1", False, []), 50, 50)


def test_clause_number_on_its_own_line_is_joined_to_its_text() -> None:
    doc = Document("h.pdf", "1", False, [Page("h.pdf", 1, "Attendance Requirements\n1.21\n"
                                                          "Students must attend.")])
    blocks = to_blocks(doc)
    assert blocks[0].section == "Attendance Requirements"
    assert blocks[0].text.startswith("1.21 Students")


# --------------------------------------------------------------------------- embed
def test_embed_batches_and_uses_the_pinned_model(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]] * len(body["input"])})

    real_client = httpx.Client
    monkeypatch.setattr(embed_mod.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    vectors = embed_mod.embed([f"t{i}" for i in range(40)], get_settings())
    assert len(vectors) == 40
    assert [len(b["input"]) for b in seen] == [32, 8]
    assert all(b["model"] == "nomic-embed-text" for b in seen)
    assert seen[0]["input"][0].startswith("search_document: ")


# --------------------------------------------------------------------------- store
class RenamableCollection:
    def __init__(self, client: "SwapClient", name: str, metadata: dict) -> None:
        self.client, self.name, self.metadata, self.rows = client, name, metadata, {}

    def add(self, ids, documents, embeddings, metadatas) -> None:
        for i, d, e, m in zip(ids, documents, embeddings, metadatas):
            self.rows[i] = (d, e, m)

    def count(self) -> int:
        return len(self.rows)

    def get(self, *, where, include, limit, offset):
        matches = [(key, row) for key, row in self.rows.items()
                   if all(row[2].get(name) == value for name, value in where.items())]
        page = matches[offset:offset + limit]
        return {"ids": [key for key, _ in page], "documents": [row[0] for _, row in page],
                "embeddings": [row[1] for _, row in page], "metadatas": [row[2] for _, row in page]}

    def modify(self, name: str) -> None:
        self.client.collections[name] = self.client.collections.pop(self.name)
        self.name = name


class SwapClient(FakeClient):
    def create_collection(self, name: str, metadata: dict) -> RenamableCollection:  # type: ignore[override]
        self.collections[name] = RenamableCollection(self, name, metadata)  # type: ignore[assignment]
        return self.collections[name]  # type: ignore[return-value]


def test_store_builds_in_staging_then_swaps_and_records_the_pin() -> None:
    client = SwapClient()
    settings = get_settings()
    chunks = chunk(_fixture_doc("fees-2026.md"), 300, 40)
    vectors = [[0.0, 1.0, 0.0, 0.0]] * len(chunks)
    assert store(chunks, vectors, settings, client=client) == len(chunks)
    assert set(client.collections) == {settings.collection}
    meta = client.collections[settings.collection].metadata
    assert meta["embed_model"] == settings.embed_model
    assert meta["dimension"] == 4
    assert meta["hnsw:space"] == "cosine" and meta["index_id"]


def test_store_refuses_mismatched_or_empty_input() -> None:
    with pytest.raises(ValueError):
        store([], [], get_settings(), client=SwapClient())


@needs_ollama
def test_full_pipeline_on_fixtures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pipeline.store

    client = SwapClient()
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURES, corpus)
    incomplete_name = "incomplete.md"
    (corpus / incomplete_name).write_text(
        "---\nsource: handbook\ntitle: Handbook\ndoc_version: 2026\npage_count: 2\n---\n"
        "Clearly legible text from the first page.\n",
        encoding="utf-8",
    )
    corrupt_name = "corrupt.pdf"
    (corpus / corrupt_name).write_bytes(b"%PDF-1.7\nfile missing all PDF objects")
    monkeypatch.setenv("CORPUS_DIR", str(corpus))
    monkeypatch.setenv("INGEST_STATE_DIR", str(corpus / "_ingestion"))
    monkeypatch.setenv("NEAR_DUPLICATE_THRESHOLD", "1")
    monkeypatch.setattr(pipeline.store, "get_client", lambda settings: client)
    assert run_pipeline(get_settings()) >= 9
    rows = client.collections["rahbar"].rows.values()
    assert any(m["superseded"] for _d, _e, m in rows)
    assert any(not m["superseded"] for _d, _e, m in rows)
    assert all(m["source"] not in {incomplete_name, corrupt_name} for _d, _e, m in rows)
    (report_path,) = (corpus / "_ingestion" / "verification").glob("*/report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    outcomes = {row["file"]: row for row in report["documents"]}
    incomplete = outcomes[incomplete_name]
    assert incomplete["checks"]["quality"]["passed"] is True
    assert incomplete["checks"]["completeness"] == {
        "passed": False,
        "reason": "expected 2 pages, found 1",
    }
    corrupt = outcomes[corrupt_name]
    assert corrupt["checks"]["quality"]["passed"] is False
    assert "Extraction failed" in corrupt["checks"]["quality"]["reason"]
    for row in (incomplete, corrupt):
        assert row["status"] == "quarantined"
        assert Path(row["quarantine_path"]).is_file()
        assert not (corpus / row["file"]).exists()


def test_fixed_chunks_ignore_structure() -> None:
    from pipeline.chunk import fixed_chunks

    doc = _fixture_doc("academic-rules-2026.md")
    chunks = fixed_chunks(doc, 100, 0)
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert all(c.section.startswith("words ") for c in chunks)


@needs_ollama
def test_exact_duplicate_is_quarantined_and_original_is_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipeline.store

    original = "handbook.md"
    copy = "copy.md"
    for filename in (original, copy):
        shutil.copyfile(FIXTURES / "academic-rules-2026.md", tmp_path / filename)
    metadata = {"source": "Registrar", "title": "Handbook", "doc_version": "2026",
                "page_count": 1}
    (tmp_path / "_index.json").write_text(json.dumps([
        {**metadata, "file": original},
        {**metadata, "file": copy},
    ]), encoding="utf-8")
    state = tmp_path / "_ingestion"
    monkeypatch.setenv("CORPUS_DIR", str(tmp_path))
    monkeypatch.setenv("INGEST_STATE_DIR", str(state))
    client = SwapClient()
    monkeypatch.setattr(pipeline.store, "get_client", lambda settings: client)

    assert run_pipeline(get_settings()) > 0
    assert {metadata["source"] for _, _, metadata in
            client.collections["rahbar"].rows.values()} == {original}

    (report_path,) = (state / "verification").glob("*/report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    original_record, copy_record = report["documents"]
    assert original_record["status"] == "accepted"
    assert original_record["sha256"] == copy_record["sha256"]
    assert copy_record["checks"]["quality"]["passed"] is True
    assert copy_record["checks"]["completeness"]["passed"] is True
    assert copy_record["checks"]["uniqueness"] == {
        "passed": False,
        "reason": "Exact duplicate of handbook.md (matching SHA-256)",
    }
    assert copy_record["status"] == "quarantined"
    assert Path(copy_record["quarantine_path"]).read_bytes() == (tmp_path / original).read_bytes()
    assert not (tmp_path / copy).exists()


def test_completeness_counts_pages_before_cleaning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipeline.extract

    monkeypatch.setenv("CORPUS_DIR", str(tmp_path))
    monkeypatch.setenv("INGEST_STATE_DIR", str(tmp_path / "_ingestion"))
    (tmp_path / "handbook.pdf").touch()
    (tmp_path / "_index.json").write_text(json.dumps([{
        "file": "handbook.pdf",
        "source": "Registrar",
        "title": "Handbook",
        "doc_version": "2026",
        "page_count": 2,
    }]), encoding="utf-8")
    document = Document("handbook.pdf", "2026", False, [
        Page("handbook.pdf", 1, "Academic rules and withdrawal deadlines."),
        Page("handbook.pdf", 2, ""),
    ])
    monkeypatch.setattr(pipeline.extract, "extract", lambda *_: document)

    accepted = verify_inputs(get_settings()).documents
    assert len(accepted) == 1
    assert [page.page for page in accepted[0].pages] == [1]


@needs_ollama
def test_near_duplicates_are_quarantined_and_prior_versions_are_archived(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CORPUS_DIR", str(tmp_path))
    monkeypatch.setenv("INGEST_STATE_DIR", str(tmp_path / "_ingestion"))
    fee_policy = ("Tuition is paid through the student portal before the posted due date. "
                  "The finance office emails a receipt to the student's university address. "
                  "Report a duplicate payment and include its transaction reference.")
    files = [
        ("handbook-v1.md", "handbook", "1", "The deadline is Week 10."),
        ("fees.md", "fees", "1", fee_policy),
        ("fees-rephrased.md", "rephrased", "1", fee_policy.replace("posted", "announced")),
        ("handbook-v2.md", "handbook", "2", "The deadline is Week 12."),
    ]
    manifest = []
    for name, doc_id, version, text in files:
        (tmp_path / name).write_text(text, encoding="utf-8")
        manifest.append({"file": name, "source": "Registrar", "title": name, "doc_id": doc_id,
                         "doc_version": version, "page_count": 1})
    (tmp_path / "_index.json").write_text(json.dumps(manifest), encoding="utf-8")
    accepted = verify_inputs(get_settings()).documents
    assert {doc.source for doc in accepted} == {"handbook-v2.md", "fees.md"}
    (report_path,) = (tmp_path / "_ingestion" / "verification").glob("*/report.json")
    records = {row["file"]: row for row in json.loads(report_path.read_text())["documents"]}
    old = records["handbook-v1.md"]
    assert old["status"] == "archived" and Path(old["archive_path"]).is_file()
    assert "Superseded by 2" in old["checks"]["recency"]["reason"]
    near = records["fees-rephrased.md"]
    assert near["status"] == "quarantined" and Path(near["quarantine_path"]).is_file()
    assert near["checks"]["uniqueness"]["reason"].startswith("Near duplicate of fees.md")
    assert near["sha256"] != records["fees.md"]["sha256"]


@needs_ollama
def test_unchanged_rerun_keeps_the_live_collection_and_calls_no_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipeline.embed
    import pipeline.store

    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURES, corpus)
    monkeypatch.setenv("CORPUS_DIR", str(corpus))
    monkeypatch.setenv("INGEST_STATE_DIR", str(corpus / "_ingestion"))
    client = SwapClient()
    monkeypatch.setattr(pipeline.store, "get_client", lambda settings: client)
    monkeypatch.setenv("NEAR_DUPLICATE_THRESHOLD", "1")
    settings = get_settings()
    count = run_pipeline(settings)
    original = client.get_collection(settings.collection)
    run = original.metadata["verification_run"]
    index_id = original.metadata["index_id"]

    def unexpected_embed(*_args):
        pytest.fail("The unchanged corpus sent text to the embedder")

    monkeypatch.setattr(pipeline.embed, "embed", unexpected_embed)
    assert run_pipeline(settings) == count
    assert client.get_collection(settings.collection) is original
    assert original.metadata["index_id"] == index_id
    reports = list((corpus / "_ingestion" / "verification").glob("*/report.json"))
    assert len(reports) == 2
    replay = next(path for path in reports if path.parent.name != run)
    report = json.loads(replay.read_text())
    assert report["reused_verification_run"] == run
    assert report["chunks_embedded"] == 0
    assert report["chunks_reused"] == count


@needs_ollama
def test_edit_embeds_one_document_and_deletion_leaves_no_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipeline.store

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    entries = [
        ("handbook.md", "handbook", "# Course withdrawal\n\nWithdraw by Week 10."),
        ("fees.md", "fees", "# Tuition payment\n\nPay tuition at the finance desk."),
    ]
    manifest = []
    for filename, doc_id, text in entries:
        (corpus / filename).write_text(text, encoding="utf-8")
        manifest.append({"file": filename, "doc_id": doc_id, "doc_version": "1",
                         "title": doc_id, "page_count": 1, "source": "Test fixture"})
    (corpus / "_index.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("CORPUS_DIR", str(corpus))
    monkeypatch.setenv("CHROMA_WRITE_BATCH_SIZE", "1")
    client = SwapClient()
    monkeypatch.setattr(pipeline.store, "get_client", lambda settings: client)
    settings = get_settings()

    assert run_pipeline(settings) == 2
    before = dict(client.get_collection(settings.collection).rows)
    (corpus / entries[0][0]).write_text(entries[0][2].replace("Week 10", "Week 12"),
                                       encoding="utf-8")
    assert run_pipeline(settings) == 2
    after = dict(client.get_collection(settings.collection).rows)
    unchanged_id = next(key for key, row in before.items() if row[2]["doc_id"] == "fees")
    assert before[unchanged_id] == after[unchanged_id]
    old_vector = next(row[1] for row in before.values() if row[2]["doc_id"] == "handbook")
    assert any("Week 12" in text and vector != old_vector for text, vector, _ in after.values())
    (corpus / entries[1][0]).unlink()
    assert run_pipeline(settings) == 1
    assert unchanged_id not in client.get_collection(settings.collection).rows
    reports = [json.loads(path.read_text()) for path in
               (corpus / "_ingestion" / "verification").glob("*/report.json")]
    assert { (report["chunks_embedded"], report["chunks_reused"]) for report in reports } == {
        (2, 0), (1, 1), (0, 1),
    }


@needs_ollama
def test_rollback_restores_archived_bytes_and_keeps_the_choice_on_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipeline.store

    state = tmp_path / "_ingestion"
    monkeypatch.setenv("CORPUS_DIR", str(tmp_path))
    monkeypatch.setenv("INGEST_STATE_DIR", str(state))
    client = SwapClient()
    monkeypatch.setattr(pipeline.store, "get_client", lambda settings: client)
    manifest = []
    for version, week in (("1", 10), ("2", 12)):
        filename = f"withdrawal-v{version}.md"
        (tmp_path / filename).write_text(f"# Withdrawal\n\nWithdraw by Week {week}.", encoding="utf-8")
        manifest.append({"file": filename, "doc_id": "withdrawal", "doc_version": version,
                         "title": "Withdrawal", "source": "Test fixture", "page_count": 1,
                         "superseded": version == "1"})
    (tmp_path / "_index.json").write_text(json.dumps(manifest), encoding="utf-8")
    settings = get_settings()
    assert run_pipeline(settings) == 1
    assert not (tmp_path / "withdrawal-v1.md").exists()
    archived, = (state / "archive").glob("*/withdrawal-v1.md")

    assert run_pipeline(settings, ("withdrawal", "1")) == 1
    restored = client.get_collection(settings.collection)
    text, _, metadata = next(iter(restored.rows.values()))
    assert "Week 10" in text and metadata["doc_version"] == "1" and not metadata["superseded"]
    assert (tmp_path / "withdrawal-v1.md").read_bytes() == archived.read_bytes()
    assert not (tmp_path / "withdrawal-v2.md").exists()
    assert list((state / "archive").glob("*/withdrawal-v2.md"))
    assert run_pipeline(settings) == 1
    assert client.get_collection(settings.collection) is restored
