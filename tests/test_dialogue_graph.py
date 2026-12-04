import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from rag import build_vector_store
from dialogue_graph import build_dialogue_graph, run_turn, grade_from

TODAY = date(2026, 12, 4)
DOCS = ROOT / "data" / "raw_docs"


class DialogueGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = build_vector_store(DOCS, dense=False)

    def setUp(self):
        self.calls = []
        def fake(question, chunks, history, context, today, guidance=None):
            self.calls.append({"question": question, "chunks": chunks, "context": context,
                               "history": history, "guidance": guidance})
            if context.grade == 7:
                return "Ты раньше участвовал в региональном этапе БВ?"
            if context.grade:
                return "Что тебе интересно?"
            return "Поняла, помогу подобрать дальнейший шаг."
        self.graph = build_dialogue_graph(self.store, fake, mode="lexical")

    def turn(self, question, thread="test", today=TODAY):
        return run_turn(self.graph, thread, question, today)

    def test_graph_executes_real_nodes(self):
        state = self.turn("Привет!")
        self.assertEqual(state["trace"], ["understand", "greeting", "finish"])
        self.assertEqual(state["llm_calls"], 0)
        self.assertEqual(state["results"], [])

    def test_ask_one_question_without_generation(self):
        state = self.turn("Хочу участвовать, но не знаю с чего начать")
        self.assertEqual(state["route"], "clarify")
        self.assertIn("В каком ты классе?", state["answer"])
        self.assertEqual(state["llm_calls"], 0)
        self.assertFalse(self.calls)

    def test_specific_question_does_not_require_grade(self):
        state = self.turn("Когда регистрация на ПРО БВ?")
        self.assertEqual(state["route"], "retrieve")
        self.assertEqual(state["llm_calls"], 1)
        self.assertIn("pro.season2026", {c["id"] for c in state["results"]})

    def test_ordinal_grade_and_persistent_interest(self):
        self.turn("Хочу участвовать")
        state = self.turn("В пятом")
        self.assertEqual(state["profile"]["grade"], 5)
        self.assertEqual(state["context"]["scope"], "pro")
        state = self.turn("Мне нравятся роботы")
        self.assertIn("робототехника", state["profile"]["interests"])
        self.assertEqual(state["context"]["scope"], "pro")
        self.assertIn("pro.directions", {c["id"] for c in state["results"]})
        self.assertIn("робототехника", self.calls[-1]["guidance"])

    def test_parent_tone(self):
        state = self.turn("Я мама, хочу помочь ребёнку начать")
        self.assertEqual(state["profile"]["role"], "родитель")
        self.assertEqual(state["route"], "clarify")
        self.assertIn("учится ребёнок", state["answer"])

    def test_thread_isolation(self):
        self.turn("Хочу участвовать", thread="a")
        self.turn("В пятом", thread="a")
        new = self.turn("Хочу участвовать", thread="b")
        self.assertIsNone(new["profile"].get("grade"))
        self.assertEqual(new["route"], "clarify")
        self.assertEqual(len(new["history"]), 2)

    def test_prior_participation(self):
        self.turn("Я в 7 классе, какой конкурс выбрать?")
        state = self.turn("Нет, раньше не участвовал")
        self.assertFalse(state["profile"]["prior_regional_bv"])
        self.assertIn("нет", self.calls[-1]["guidance"])

    def test_expired_event(self):
        self.turn("Хочу на дистанционную проектную сессию БВ")
        state = self.turn("Как записаться?", today=date(2026,12,25))
        self.assertNotIn("prep.dec2026", {c["id"] for c in state["results"]})
        self.assertIn("prep.december", {c["id"] for c in state["results"]})

    def test_history_window_and_profile_persistence(self):
        self.turn("Я в 8 классе, хочу участвовать в БВ")
        for _ in range(6):
            state = self.turn("Какие есть направления?")
        self.assertLessEqual(len(state["history"]), 8)
        self.assertEqual(state["profile"]["grade"], 8)

    def test_ordinal_not_extracted_without_context(self):
        self.assertEqual(grade_from("В седьмом классе", ""), 7)
        self.assertIsNone(grade_from("В седьмом", "Какие направления?"))
        self.assertEqual(grade_from("В седьмом", "В каком ты классе?"), 7)


if __name__ == "__main__":
    unittest.main()
