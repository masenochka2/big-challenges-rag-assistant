import json
import tempfile
import time
import unittest
from pathlib import Path

from evaluate import compare_models, compare_prompts, load_evaluated
from prepare import HERE, file_digest, prepare, write_rows
from run import stream_result


class ExperimentTest(unittest.TestCase):
    def test_exact_case_files(self):
        with tempfile.TemporaryDirectory() as directory:
            for version, count, field in (
                ("p0", 60, "case_file_sha256"),
                ("p1", 10, "cases_sha256"),
            ):
                cases = prepare(version)
                self.assertEqual(len(cases), count)
                output = Path(directory) / f"{version}.jsonl"
                write_rows(output, cases)
                manifest = json.loads((HERE / f"data/{version}_manifest.json").read_text())
                self.assertEqual(file_digest(output), manifest[field])

    def test_archived_metrics(self):
        p0, p1 = load_evaluated("p0"), load_evaluated("p1")
        self.assertEqual((len(p0), len(p1)), (240, 10))
        for filename, calculated in [
            ("model_comparison.json", compare_models(p0)),
            ("prompt_comparison.json", compare_prompts(p0, p1)),
        ]:
            expected = json.loads((HERE / "results" / filename).read_text(encoding="utf-8"))
            self.assertEqual(calculated, expected)

    def test_stream(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"Привет"}}]}',
            'data: {"choices":[{"delta":{"content":"!"},"finish_reason":"stop"}]}',
            'data: {"usage":{"prompt_tokens":10,"completion_tokens":2,"cost":0.001}}',
            "data: [DONE]",
        ]
        result = stream_result(lines, "chat", time.perf_counter())
        self.assertEqual(result["answer"], "Привет!")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["input_tokens"], 10)

    def test_truncated_transport(self):
        lines = ['data: {"choices":[{"delta":{"content":"Привет"}}]}']
        with self.assertRaises(RuntimeError):
            stream_result(lines, "chat", time.perf_counter())


if __name__ == "__main__":
    unittest.main()
