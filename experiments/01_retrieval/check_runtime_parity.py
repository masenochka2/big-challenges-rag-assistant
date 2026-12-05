"""Offline regression for the production retriever against archived experiment ranks."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from offline_guard import isolate_network

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--kb", type=Path, default=ROOT / "data/raw_docs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    isolate_network()
    sys.path.insert(0, str(ROOT / "app"))
    from retrieval.retriever import HybridRetriever

    rows = [json.loads(line) for line in (ROOT / "data/evaluation/retrieval_dataset.jsonl").read_text().splitlines()]
    archive = {
        row["question_id"]: row["top10"]
        for line in (HERE / "results/full_v2/rankings.jsonl").read_text().splitlines()
        if (row := json.loads(line))["method"] == "e5_large_char_tfidf"
    }
    quantization = {
        row["question_id"]: row["ranked_ids"]
        for line in (HERE / "quantization/results/e5_large_int8.jsonl").read_text().splitlines()
        if (row := json.loads(line))["method"] == "hybrid"
    }
    started = time.perf_counter()
    retriever = HybridRetriever.from_directory(args.kb, args.model_dir)
    print(f"Built {len(retriever.cards)} cards in {time.perf_counter()-started:.1f}s", flush=True)
    observations = []
    for q in rows:
        result = retriever.search(q["question"], top_k=10)
        ranking = [card["id"] for card in result]
        qid = q["question_id"]
        observations.append({"question_id": qid, "split": q["split"], "answer_status": q["answer_status"],
                             "top_score": result[0]["score"], "top10": ranking,
                             "matches_full": ranking == archive[qid], "matches_quantization": ranking == quantization[qid]})
        if len(observations) % 50 == 0:
            print(f"{len(observations)}/{len(rows)}", flush=True)

    # A score is not a calibrated probability. Test a conservative lower-tail cutoff
    # on dev only: keep at least 95% of answerable/partial requests.
    covered = {"answerable", "partial"}
    dev = [r for r in observations if r["split"] == "dev" and r["answer_status"] in covered]
    candidates = sorted({r["top_score"] for r in dev})
    threshold = max(t for t in candidates if sum(r["top_score"] >= t for r in dev) / len(dev) >= .95)
    def gate(split, status):
        group = [r for r in observations if r["split"] == split and r["answer_status"] in status]
        return {"n": len(group), "accepted": sum(r["top_score"] >= threshold for r in group),
                "rejected": sum(r["top_score"] < threshold for r in group)}
    metrics = {
        "cards": len(retriever.cards), "queries": len(observations),
        "kb_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.kb.glob("*.md"))},
        "top10_equal_full": sum(r["matches_full"] for r in observations),
        "top10_equal_quantization": sum(r["matches_quantization"] for r in observations),
        "threshold_diagnostic": {
            "candidate_from_dev": threshold, "selection": "max observed dev threshold retaining >=95% covered queries",
            **{split: {name: gate(split, statuses) for name, statuses in [
                ("covered", covered), ("no_evidence", {"no_evidence"}), ("needs_clarification", {"needs_clarification"})
            ]} for split in ("dev", "test")},
        },
        "observations": observations,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in metrics.items() if k != "observations"}, ensure_ascii=False, indent=2), flush=True)
    assert metrics["top10_equal_full"] == metrics["top10_equal_quantization"] == len(rows), "Ranking drift"


if __name__ == "__main__":
    main()
