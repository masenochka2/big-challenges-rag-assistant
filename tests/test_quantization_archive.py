import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "experiments/01_retrieval"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class QuantizationArchiveTests(unittest.TestCase):
    def test_fp32_int8_pairs_complete(self):
        for model in ("minilm", "e5_large"):
            series = []
            for precision in ("fp32", "int8"):
                rows = read_rows(HERE / f"quantization/results/{model}_{precision}.jsonl")
                keys = {(r["question_id"], r["method"]) for r in rows}
                self.assertEqual(len(keys), len(rows))
                self.assertEqual(len(keys), 300)
                series.append(keys)
            self.assertEqual(series[0], series[1])

    def test_e5_int8_matches_first_experiment(self):
        full = {r["question_id"]: r["top10"] for r in read_rows(HERE / "results/full_v2/rankings.jsonl")
                if r["method"] == "e5_large_char_tfidf"}
        ablation = {r["question_id"]: r["ranked_ids"] for r in read_rows(HERE / "quantization/results/e5_large_int8.jsonl")
                    if r["method"] == "hybrid"}
        self.assertEqual(len(full), 150)
        self.assertEqual(full, ablation)
