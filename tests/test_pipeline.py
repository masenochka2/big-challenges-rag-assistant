import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from pipeline import RetrievalSettings, build_retriever, has_candidates, knowledge_revision
from prompts import format_context
from retrieval.artifacts import validate_artifact


def settings(**overrides):
    return RetrievalSettings.from_settings(ROOT, lambda name, default: overrides.get(name, default))


class PipelineTests(unittest.TestCase):
    def test_default_preserves_legacy_mvp(self):
        conf = settings()
        self.assertEqual((conf.mode, conf.top_k, conf.min_score), ("legacy", 3, .18))

    def test_v2_opt_in_and_no_uncalibrated_threshold(self):
        conf = settings(RAG_RETRIEVER="e5_large_int8")
        self.assertEqual((conf.top_k, conf.min_score), (5, None))
        self.assertEqual(conf.model_dir, ROOT / "models")
        self.assertEqual(settings(RAG_RETRIEVER="e5_large_int8", RAG_MIN_SCORE="0.62").min_score, .62)
        self.assertTrue(has_candidates([{"score": .1}], None))
        self.assertFalse(has_candidates([], None))
        self.assertFalse(has_candidates([{"score": .1}], .18))

    def test_invalid_config(self):
        for overrides in ({"RAG_RETRIEVER":"unknown"}, {"RAG_THREADS":"0"}, {"RAG_MIN_SCORE":"nan"}):
            with self.assertRaises(ValueError):
                settings(**overrides)

    @patch("pipeline.LegacyRetriever")
    def test_legacy_router(self, legacy):
        conf = settings()
        self.assertIs(build_retriever(ROOT, conf.mode, conf.model_dir, conf.threads), legacy.return_value)
        legacy.assert_called_once_with(ROOT)

    @patch("pipeline.HybridRetriever.from_directory")
    @patch("pipeline.validate_model_dir")
    def test_v2_router(self, validate, build):
        conf = settings(RAG_RETRIEVER="e5_large_int8")
        self.assertIs(build_retriever(ROOT, conf.mode, conf.model_dir, conf.threads), build.return_value)
        validate.assert_called_once_with(conf.model_dir)
        build.assert_called_once_with(ROOT, conf.model_dir, threads=4)

    @patch("pipeline.HybridRetriever.from_directory")
    @patch("pipeline.LegacyRetriever")
    def test_missing_model_never_silently_switches(self, legacy, build):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                build_retriever(ROOT, "e5_large_int8", Path(temp), 4)
        legacy.assert_not_called()
        build.assert_not_called()

    def test_model_artifact_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "model.onnx"
            content = b"demo artifact"
            model.write_bytes(content)
            validate_artifact(model, len(content), hashlib.sha256(content).hexdigest())
            with self.assertRaises(ValueError):
                validate_artifact(model, len(content), "0" * 64)

    def test_knowledge_revision_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            kb = folder / "test.md"
            kb.write_text("before")
            before = knowledge_revision(folder)
            kb.write_text("after")
            self.assertNotEqual(before, knowledge_revision(folder))

    def test_context_retains_official_url_and_legacy_source(self):
        cards = [{"source": "kb.md", "title": "Rules", "text": "Text", "source_url": "https://example.org"},
                 {"source": "legacy.md", "title": "Legacy", "text": "Text"}]
        prompt = format_context(cards)
        self.assertIn("Источник: https://example.org", prompt)
        self.assertIn("Источник: legacy.md", prompt)
