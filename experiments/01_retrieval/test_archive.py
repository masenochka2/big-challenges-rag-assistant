import csv
import hashlib
import json
import unittest
from pathlib import Path

from evaluate_full import aggregate, METHODS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.queries = read_jsonl(ROOT / "data/evaluation/retrieval_dataset.jsonl")
        cls.first = read_jsonl(RESULTS / "dev_v1/dev_rankings.jsonl")
        cls.full = read_jsonl(RESULTS / "full_v2/rankings.jsonl")

    def test_locked_dataset(self):
        path = ROOT / "data/evaluation/retrieval_dataset.jsonl"
        config = json.loads((RESULTS / "full_v2/config.json").read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), config["dataset_sha256"])
        self.assertEqual(len(self.queries), 150)

    def test_complete_run(self):
        self.assertEqual(len(self.full), 150 * 16)
        self.assertEqual(len({(r["question_id"],r["method"]) for r in self.full}), len(self.full))
        self.assertEqual({r["method"] for r in self.full},set(METHODS))

    def test_reproduce_first_rankings(self):
        lookup = {(r["question_id"], r["method"]):r["top10"] for r in self.full if r["split"]=="dev"}
        self.assertEqual(len(self.first), 450)
        for record in self.first:
            self.assertEqual(lookup[(record["question_id"],record["method"])], record["top10"])

    def test_reported_metrics_match_rankings(self):
        with (RESULTS / "full_v2/metrics.csv").open(encoding="utf-8") as file:
            recorded = list(csv.DictReader(file))
        computed = aggregate(self.full, METHODS)
        self.assertEqual(len(computed),len(recorded))
        for a,b in zip(computed,recorded):
            for key, value in a.items():
                if isinstance(value,(int,float)):
                    self.assertAlmostEqual(float(b[key]),value,places=7)
                else:
                    self.assertEqual(b[key],value)
        winner = next(r for r in computed if r["split"]=="test" and r["subset"]=="answerable"
                      and r["method"]=="e5_large_char_tfidf")
        self.assertEqual(winner["n"],72)
        self.assertAlmostEqual(winner["recall@5"],.5683)


if __name__=="__main__":
    unittest.main()
