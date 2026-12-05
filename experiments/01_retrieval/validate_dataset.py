import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from corpus import load_cards

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED_KB = "9adebfc8c4a12f37baf08e151a770d348ace12ff0c391028b57ea401b70e1bb7"
EXPECTED_DATASET = "8670c845e96bb193ea9deaebafb4e4273edf1705d1a29bf1983e148a3ff926e6"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", type=Path, default=ROOT/"data/raw_docs/big_challenges_nsk.md")
    parser.add_argument("--dataset", type=Path, default=ROOT/"data/evaluation/retrieval_dataset.jsonl")
    args = parser.parse_args()
    kb_hash = hashlib.sha256(args.kb.read_bytes()).hexdigest()
    dataset_hash = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if kb_hash != EXPECTED_KB or dataset_hash != EXPECTED_DATASET:
        raise ValueError(f"Different snapshot: KB={kb_hash}, dataset={dataset_hash}")
    cards = load_cards(args.kb)
    records = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines()]
    ids = {card["id"] for card in cards}
    assert len(cards) == len(ids) == 93
    assert {r["question_id"] for r in records} == {f"q{i:03d}" for i in range(1,151)}
    assert len(records) == 150
    assert Counter(r["split"] for r in records) == {"dev":50,"test":100}
    assert Counter(r["answer_status"] for r in records) == {
        "answerable":112,"partial":29,"needs_clarification":5,"no_evidence":4
    }
    for r in records:
        core, support = set(r["core_ids"]), set(r["support_ids"])
        assert not core & support and (core | support) <= ids
        assert r["relevance"] == {**dict.fromkeys(support,1),**dict.fromkeys(core,2)}
        assert r["answer_status"] != "answerable" or core
    print("Validated 93 cards and 150 queries. Both snapshot hashes match.")


if __name__ == "__main__":
    main()
