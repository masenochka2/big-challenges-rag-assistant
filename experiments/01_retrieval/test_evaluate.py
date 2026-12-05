import unittest
from evaluate import BM25, evaluate_ranking, rrf, clean


class RetrievalMetricsTest(unittest.TestCase):
    def test_partial_coverage(self):
        ids = ["a","b","c","d","e"]
        q = {"core_ids":["a","b","c"], "relevance":{"a":2,"b":2,"c":2,"d":1}}
        r = evaluate_ranking([0,3,1,4,2], q, ids)
        self.assertAlmostEqual(r["recall@3"], 2/3)
        self.assertEqual(r["hit@3"], 1)
        self.assertEqual(r["all_core@3"], 0)
        self.assertEqual(r["all_core@5"], 1)
        self.assertEqual(r["mrr@10"], 1)
        self.assertLess(r["ndcg@3"], 1)

    def test_no_evidence(self):
        r = evaluate_ranking([0,1], {"core_ids":[], "relevance":{}}, ["a","b"])
        self.assertIsNone(r["recall@5"])
        self.assertIsNone(r["ndcg@5"])

    def test_bm25(self):
        scores = BM25(["критерии оценки", "программы роботов"]).score("критерии")
        self.assertGreater(scores[0], scores[1])

    def test_rrf(self):
        out = rrf([0,1,2], [1,0,2], 3)
        self.assertAlmostEqual(out[0], out[1])
        self.assertGreater(out[0], out[2])

    def test_clean_sources(self):
        self.assertEqual(clean("Текст со [ссылкой](https://a.org).\nИсточник: https://b.org"),
                         "Текст со ссылкой.")


if __name__ == "__main__":
    unittest.main()
