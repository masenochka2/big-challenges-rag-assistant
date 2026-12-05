import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from retrieval.corpus import clean, index_text, load_cards
from retrieval.encoder import Encoder
from retrieval.retriever import HybridRetriever
from retrieval.scoring import hybrid_scores, rank


class FakeEncoder:
    def embedding(self, texts, is_query=False, batch=4):
        if is_query:
            return np.array([[1., 0.]], dtype=np.float32)
        return np.array([[1., 0.], [0., 1.]], dtype=np.float32)


class RetrievalTests(unittest.TestCase):
    def test_metadata_boundaries_and_original_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "kb.md"
            path.write_text(
                '# Intro\n## Section\n<!-- {"id":"a","source_url":"https://a.org"} -->\n'
                'Критерии [конкурса](https://a.org)\nИсточник: https://a.org\n'
                '<!-- {"id":"b"} -->\nСмены и курсы\n', encoding="utf-8"
            )
            cards = load_cards(path)
        self.assertEqual([card["id"] for card in cards], ["a", "b"])
        self.assertIn("https://a.org", cards[0]["text"])
        self.assertEqual(index_text(cards[0]), "Section\nКритерии конкурса")
        self.assertEqual(cards[0]["source_url"], "https://a.org")

    def test_real_kb_metadata(self):
        cards = load_cards(ROOT / "data/raw_docs/big_challenges_nsk.md")
        self.assertEqual(len(cards), 93)
        self.assertEqual(len({card["id"] for card in cards}), 93)

    def test_e5_prefixes(self):
        encoder = Encoder.__new__(Encoder)
        encoder.name = "e5_large"
        self.assertEqual(encoder.prepare("текст", True), "query: текст")
        self.assertEqual(encoder.prepare("текст"), "passage: текст")
        encoder.name = "minilm"
        self.assertEqual(encoder.prepare("текст"), "текст")

    def test_hybrid_search_contract(self):
        cards = [
            {"id": "a", "title": "Критерии", "text": "Критерии оценки", "source": "kb.md", "source_url": "https://a.org"},
            {"id": "b", "title": "Курсы", "text": "Подготовка", "source": "kb.md"},
        ]
        retriever = HybridRetriever(cards, FakeEncoder())
        results = retriever.search("критерии", top_k=1)
        self.assertEqual(results[0]["chunk_id"], "a")
        self.assertEqual(results[0]["source_url"], "https://a.org")
        self.assertAlmostEqual(results[0]["score"], .75 * results[0]["semantic_score"] + .25 * results[0]["keyword_score"])
        self.assertEqual(retriever.search(" "), [])
        self.assertEqual(retriever.search("критерии", top_k=0), [])

    def test_deterministic_ties_and_fusion(self):
        np.testing.assert_allclose(hybrid_scores(np.array([1., 0.]), np.array([0., 1.])), [.75, .25])
        self.assertEqual(rank([.5, .5], ["z", "a"]), [1, 0])


if __name__ == "__main__":
    unittest.main()
