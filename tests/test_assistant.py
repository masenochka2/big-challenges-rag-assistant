import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from conversation import build_query_context, competition, GREETING
from prompts import build_messages
from rag import build_vector_store, retrieve_relevant_chunks, active_on, event_status, DEFAULT_MODEL

TODAY = date(2026, 12, 4)
DOCS = ROOT / "data" / "raw_docs"


class FakeEncoder:
    """Only checks the dense pipeline contract, not model quality."""
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(texts)
        return np.ones((len(texts), 4))


class AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = build_vector_store(DOCS, dense=False)

    def plan(self, question, history=None, today=TODAY):
        context = build_query_context(question, history)
        chunks = retrieve_relevant_chunks(
            context.query, self.store, mode="lexical", scope=context.scope,
            today=today, required_ids=context.required_ids,
        )
        return context, chunks, build_messages(question, chunks, history or [], context, today)

    def test_knowledge_cards(self):
        chunks = self.store["chunks"]
        self.assertEqual(len(chunks), 30)
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
        for c in chunks:
            self.assertTrue(c["source_url"].startswith("https://"))
            self.assertTrue(c["text"])
            self.assertIn(c["scope"], {"bv", "pro", "both"})

    def test_greeting(self):
        self.assertTrue(GREETING.fullmatch("Привет!"))
        self.assertFalse(GREETING.fullmatch("Привет, как подать заявку?"))

    def test_contest_names(self):
        self.assertEqual(competition("Расскажи про БВ"), "bv")
        self.assertEqual(competition("Что такое ПРО БВ?"), "pro")
        self.assertEqual(competition("Чем БВ отличаются от ПРО БВ?"), "both")

    def test_beginner(self):
        _, chunks, _ = self.plan("Я хочу участвовать, но не знаю, с чего начать")
        self.assertIn("guide.overview", {c["id"] for c in chunks})

    def test_seventh_grade_choice(self):
        ctx, chunks, _ = self.plan("Я в 7 классе, какой конкурс выбрать?")
        self.assertEqual(ctx.scope, "both")
        self.assertEqual(ctx.grade, 7)
        self.assertTrue({"guide.compare", "bv.eligibility", "pro.eligibility"} <= {c["id"] for c in chunks})

    def test_family_track(self):
        ctx, chunks, messages = self.plan("Я мама, дочка в 3 классе, можно ли нам семейный трек?")
        self.assertEqual((ctx.role, ctx.grade, ctx.scope), ("родитель", 3, "pro"))
        self.assertIn("pro.directions", {c["id"] for c in chunks})
        self.assertIn("роль: родитель", messages[0]["content"])

    def test_mentor_lab(self):
        ctx, chunks, _ = self.plan("Я педагог, где провести эксперимент с учениками?")
        self.assertEqual(ctx.role, "наставник")
        self.assertIn("prep.practicum", {c["id"] for c in chunks})

    def test_project_session_followup(self):
        history = [
            {"role": "user", "content": "Хочу на дистанционную проектную сессию БВ"},
            {"role": "assistant", "content": "Есть декабрьская сессия."},
        ]
        ctx, chunks, messages = self.plan("Как записаться?", history)
        self.assertEqual(ctx.scope, "bv")
        self.assertIn("проектную сессию", ctx.query)
        self.assertIn("prep.dec2026", {c["id"] for c in chunks})
        self.assertEqual(messages[1:3], history)
        self.assertEqual(messages[-1], {"role":"user","content":"Как записаться?"})
        self.assertIn("Приём заявок открыт", messages[0]["content"])

    def test_independent_question_no_previous_topic(self):
        history = [{"role": "user", "content": "Какие направления БВ?"}]
        ctx, chunks, _ = self.plan("Сроки регистрации", history)
        self.assertNotIn("направления", ctx.query)
        self.assertIn("bv.registration", {c["id"] for c in chunks})
        self.assertNotIn("prep.dec2026", ctx.required_ids)

    def test_short_interest_reply(self):
        history = [
            {"role":"user", "content":"Я в 5 классе"},
            {"role":"assistant", "content":"Что тебе интересно?"},
        ]
        ctx, _, _ = self.plan("Роботы", history)
        self.assertEqual(ctx.grade, 5)
        self.assertEqual(ctx.scope, "pro")
        self.assertIn("Роботы", ctx.query)

    def test_switch_contest(self):
        history = [{"role":"user","content":"Расскажи о ПРО БВ"}]
        ctx, chunks, _ = self.plan("А теперь про основной конкурс БВ", history)
        self.assertEqual(ctx.scope, "bv")
        self.assertTrue(all(c["scope"] != "pro" for c in chunks))

    def test_expired_pro_registration(self):
        _, chunks, _ = self.plan("Когда регистрация на ПРО БВ?")
        card = next(c for c in chunks if c["id"] == "pro.season2026")
        self.assertIn("закрыта", card["text"])
        self.assertEqual(card["season"], "2026")

    def test_announcement_status(self):
        card = next(c for c in self.store["chunks"] if c["id"] == "prep.dec2026")
        self.assertIn("открыт", event_status(card, TODAY))
        self.assertIn("завершён", event_status(card, date(2026, 12, 10)))
        self.assertIn("идёт", event_status(card, date(2026, 12, 16)))
        self.assertFalse(active_on(card, date(2026, 12, 25)))
        _, chunks, _ = self.plan("Как записаться на проектную сессию БВ?", today=date(2026,12,25))
        self.assertNotIn("prep.dec2026", {c["id"] for c in chunks})
        self.assertIn("prep.december", {c["id"] for c in chunks})

    def test_out_of_domain_not_forced_into_previous_topic(self):
        history = [{"role":"user","content":"Я в 8 классе, хочу участвовать в БВ"}]
        context, _, messages = self.plan("Какая погода в Новосибирске?", history)
        self.assertIsNone(context.scope)
        self.assertEqual(context.query, "Какая погода в Новосибирске?")
        self.assertIn("Если вопрос вне темы", messages[0]["content"])

    def test_dense_contract(self):
        encoder = FakeEncoder()
        store = build_vector_store(DOCS, model_name=DEFAULT_MODEL, model=encoder)
        result = retrieve_relevant_chunks("Как участвовать?", store, today=TODAY, mode="dense")
        self.assertTrue(result)
        self.assertTrue(all(x.startswith("passage: ") for x in encoder.calls[0]))
        self.assertEqual(encoder.calls[1], ["query: Как участвовать?"])
        self.assertTrue(np.allclose([x["semantic_score"] for x in result], 1))

    def test_seventh_grade_prior_participation_reply(self):
        history = [
            {"role":"user","content":"Я в 7 классе, какой конкурс выбрать?"},
            {"role":"assistant","content":"Раньше ты участвовал в региональном этапе?"},
        ]
        ctx, chunks, _ = self.plan("Раньше я в БВ не участвовал", history)
        self.assertEqual(ctx.scope, "both")
        self.assertTrue({"bv.eligibility","pro.eligibility"} <= {c["id"] for c in chunks})

    def test_session_is_not_contest_application(self):
        history = [
            {"role":"user","content":"Хочу на дистанционную проектную сессию БВ"},
            {"role":"assistant","content":"Есть декабрьская сессия."},
            {"role":"user","content":"Как записаться?"},
            {"role":"assistant","content":"Через форму записи."},
        ]
        ctx, chunks, _ = self.plan("Это уже заявка на конкурс?", history)
        self.assertIn("проектную сессию", ctx.query)
        self.assertTrue({"prep.dec2026","bv.registration"} <= {c["id"] for c in chunks})

    def test_preparing_project_active_opportunity(self):
        history = [{"role":"user","content":"Я в 8 классе, хочу участвовать в БВ"}]
        _, chunks, _ = self.plan("У меня уже есть проект по ИИ, как его доработать?", history)
        self.assertIn("prep.dec2026", {c["id"] for c in chunks})

    def test_citations_and_bounded_history(self):
        history = [{"role":"user","content":f"message {i}"} for i in range(12)]
        _, chunks, messages = self.plan("Что такое БВ?", history)
        self.assertLessEqual(len(messages), 10)
        self.assertIn("[1]", messages[0]["content"])
        self.assertIn(chunks[0]["source_url"], messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
