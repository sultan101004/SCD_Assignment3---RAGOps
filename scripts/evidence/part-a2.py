"""Run incremental ingestion or archive rollback against real Kubernetes Jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--ollama-url", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--namespace", default="rahbar")
    parser.add_argument("--cronjob", default="reindex")
    parser.add_argument("--chroma-url", default="http://chroma:8000")
    parser.add_argument("--case", choices=("delta", "rollback"), default="delta")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = uuid4().hex[:8]
    collection = f"rahbar-a2-{run}"
    corpus = f"/corpus/a2-{run}"
    loader = f"corpus-a2-{run}"
    kube = ["kubectl", "--context", args.context, "-n", args.namespace]
    chroma_api = args.chroma_url.rstrip("/") + "/api/v2/tenants/default_tenant/databases/default_database"

    def kubectl(*commands: str, data: bytes | str | None = None, capture: bool = False):
        return subprocess.run([*kube, *commands], input=data, check=True,
                              text=not isinstance(data, bytes), capture_output=capture).stdout

    def wget(path: str, body: dict | None = None):
        commands = ["exec", loader, "--", "wget", "-qO-"]
        if body is not None:
            commands += ["--header", "Content-Type: application/json",
                         "--post-data", json.dumps(body)]
        return json.loads(kubectl(*commands, f"{chroma_api}/{path}", capture=True))

    def pipeline(phase: str, *indexer_args: str) -> dict:
        job = f"part-a2-{phase}-{run}"
        manifest = yaml.safe_load(kubectl("create", "job", f"--from=cronjob/{args.cronjob}",
                                         job, "--dry-run=client", "-o", "yaml", capture=True))
        container = next(item for item in manifest["spec"]["template"]["spec"]["containers"]
                         if item["name"] == "indexer")
        container["image"] = args.image
        if indexer_args:
            container["args"] = list(indexer_args)
        settings = {"CORPUS_DIR": corpus, "CHROMA_COLLECTION": collection,
                    "OLLAMA_URL": args.ollama_url, "INGEST_STATE_DIR": f"{corpus}/_ingestion"}
        env = [item for item in container.get("env", []) if item["name"] not in settings]
        container["env"] = env + [{"name": key, "value": value} for key, value in settings.items()]
        kubectl("create", "-f", "-", data=yaml.safe_dump(manifest))
        kubectl("wait", "--for=condition=complete", f"job/{job}", "--timeout=180s")
        events = list(map(json.loads, kubectl("logs", f"job/{job}", "-c", "indexer",
                                            capture=True).splitlines()))
        summary = next(row for row in events if row.get("msg") == "incremental indexing")
        report_event = next(row for row in events if row.get("msg") == "verification report")
        report = json.loads(kubectl("exec", loader, "--", "cat", report_event["path"],
                                    capture=True))
        info = wget(f"collections/{collection}")
        rows = wget(f"collections/{info['id']}/get",
                    {"include": ["documents", "metadatas", "embeddings"]})
        records = {}
        counts: Counter[str] = Counter()
        for chunk_id, text, metadata, vector in zip(
            rows["ids"], rows["documents"], rows["metadatas"], rows["embeddings"], strict=True,
        ):
            counts[metadata["doc_id"]] += 1
            records[chunk_id] = {"document_id": metadata["doc_id"], "text": text,
                                 "version": metadata["doc_version"],
                                 "superseded": metadata["superseded"],
                                 "dimensions": len(vector), "embedding_sha256": hashlib.sha256(
                                     json.dumps(vector, separators=(",", ":")).encode(),
                                 ).hexdigest()}
        return {"job": job, "index_id": info["metadata"]["index_id"],
                "embedding_model": info["metadata"]["embed_model"],
                "chunks_embedded": summary["chunks_embedded"],
                "chunks_reused": summary["chunks_reused"],
                "model_embed_batches": sum(row.get("logger") == "rahbar.indexer.embed"
                                           for row in events),
                "chunks_by_document_id": dict(counts), "records": records,
                "archive": {row["file"]: row["archive_path"] for row in report["documents"]
                            if row["status"] == "archived"},
                "restored_versions": report.get("restored_versions", {}),
                "rollback": next((row for row in events if row.get("msg") == "archive restored"),
                                 None)}

    def save_evidence(**runs: dict) -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"context": args.context, "collection": collection, **runs}
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    loader_spec = yaml.safe_load((ROOT / "k8s/tools/corpus-loader.yaml").read_text())
    loader_spec["metadata"]["name"] = loader
    loader_spec["metadata"]["labels"]["app"] = "indexer"
    kubectl("create", "-f", "-", data=yaml.safe_dump(loader_spec))
    try:
        kubectl("wait", "--for=condition=Ready", f"pod/{loader}", "--timeout=90s")
        kubectl("exec", loader, "--", "mkdir", corpus)
        with tempfile.TemporaryDirectory(prefix="rahbar-a2-") as fixtures:
            subprocess.run([sys.executable, str(ROOT / "corpus/make_verification_batches.py"),
                            fixtures], check=True)
            baseline_path = Path(fixtures) / ("batch-a-and-b" if args.case == "rollback" else "batch-a")
            tar = subprocess.check_output(["tar", "-C", str(baseline_path), "-cf", "-", "."])
            kubectl("exec", "-i", loader, "--", "tar", "xf", "-", "-C", corpus, data=tar)
            first = pipeline("initial")
            if args.case == "rollback":
                previous = [row for row in first["records"].values()
                            if row["document_id"] == "withdrawal"]
                assert previous and all(row["version"] == "2" for row in previous)
                assert any("Week 12" in row["text"] for row in previous)
                original_archive = first["archive"]["withdrawal-v1.md"]
                restored = pipeline("restore", "--restore-doc", "withdrawal", "1")
                live = [row for row in restored["records"].values()
                        if row["document_id"] == "withdrawal"]
                assert live and all(row["version"] == "1" and not row["superseded"] for row in live)
                assert any("Week 10" in row["text"] for row in live)
                assert restored["restored_versions"] == {"withdrawal": "1"}
                assert restored["rollback"]["version"] == "1"
                kubectl("exec", loader, "--", "test", "-f", original_archive)
                kubectl("exec", loader, "--", "test", "-f", restored["archive"]["withdrawal-v2.md"])
                rerun = pipeline("rerun")
                assert rerun["chunks_embedded"] == rerun["model_embed_batches"] == 0
                assert rerun["index_id"] == restored["index_id"]
                assert rerun["records"] == restored["records"]
                restored["searchable_withdrawal_chunks_by_version"] = {"1": len(live), "2": 0}
                save_evidence(initial=first, restored=restored, unchanged_rerun=rerun)
                print(f"Week 10 restored; version 2 has zero searchable chunks. Evidence: {args.out}.")
                return
            edited_file = "withdrawal-v1.md"
            revised = (baseline_path / edited_file).read_text().replace("Week 10", "Week 12")
            kubectl("exec", "-i", loader, "--", "sh", "-c", 'cat > "$1"', "--",
                    f"{corpus}/{edited_file}", data=revised)
            changed = pipeline("edit")

        before = first["records"]
        after = changed["records"]
        stable = {key: row for key, row in before.items() if row["document_id"] != "withdrawal"}
        assert stable and all(after[key] == row for key, row in stable.items())
        updated = [row for row in after.values() if row["document_id"] == "withdrawal"]
        previous_vectors = {row["embedding_sha256"] for row in before.values()
                            if row["document_id"] == "withdrawal"}
        assert any("Week 12" in row["text"] for row in updated)
        assert all(row["embedding_sha256"] not in previous_vectors for row in updated)
        assert changed["chunks_embedded"] == len(updated)
        assert changed["chunks_reused"] == len(stable)

        kubectl("exec", loader, "--", "rm", f"{corpus}/lab-equipment.md")
        deleted = pipeline("delete")
        assert deleted["chunks_embedded"] == deleted["model_embed_batches"] == 0
        assert deleted["records"] == {
            key: row for key, row in after.items() if row["document_id"] != "lab-equipment"
        }
        deleted["chunks_by_document_id"]["lab-equipment"] = 0
        save_evidence(initial=first, edited=changed, deleted=deleted)
        print(f"Edit embedded {changed['chunks_embedded']} and reused {changed['chunks_reused']}. "
              f"Deleted document has zero chunks. Evidence saved to {args.out}.")
    finally:
        kubectl("delete", "pod", loader, "--wait=false")


if __name__ == "__main__":
    main()
