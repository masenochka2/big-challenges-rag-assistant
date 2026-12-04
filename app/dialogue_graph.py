"""Experimental, session-scoped LangGraph workflow over the V2 RAG."""
from dataclasses import asdict, replace
from datetime import date
import re
from typing import Any, Callable, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from config import WELCOME
from conversation import GREETING, GRADE, QueryContext, build_query_context, competition, role_from
from rag import local_today, retrieve_relevant_chunks


class Profile(TypedDict, total=False):
    role: str | None
    grade: int | None
    competition: str | None
    project_stage: str | None
    interests: list[str]
    prior_regional_bv: bool | None


class DialogueState(TypedDict, total=False):
    question: str
    today: str
    profile: Profile
    history: list[dict]
    context: dict
    intent: str
    route: str
    next_step: str
    results: list[dict]
    answer: str
    trace: list[str]
    llm_calls: int


ORDINALS = {
    "перв": 1, "втор": 2, "треть": 3, "четв[её]рт": 4, "пят": 5,
    "шест": 6, "седьм": 7, "восьм": 8, "девят": 9, "десят": 10, "одиннадцат": 11,
}
INTERESTS = {
    "робототехника": r"робот|робототех",
    "программирование и ИИ": r"программир|нейросет|компьютерн\w* зрени|искусственн\w* интеллект|\bии\b",
    "биология и медицина": r"биолог|медицин|растен|генетик",
    "физика и инженерия": r"физик|инженер|электрон",
    "экология": r"экологи|климат",
    "математика": r"математ",
}
START_GOAL = re.compile(r"хочу\s+(?:участв|попроб|начать|помочь.{0,30}начать)|с чего (?:мне )?начать|как начать|не знаю,?\s*(?:с чего|что делать)", re.I)
SPECIFIC = re.compile(r"дедлайн|срок|регистрац|запис|заявк|защит|сесси|направлен|тестир|услови|положени|правил|практикум", re.I)


def grade_from(text: str, previous_answer: str) -> int | None:
    if match := GRADE.search(text):
        return int(match.group(1))
    asked_grade = bool(re.search(r"класс", previous_answer, re.I) and "?" in previous_answer)
    if asked_grade and (match := re.fullmatch(r"(?:в\s+)?(1[01]|[1-9])(?:[- ]?(?:м|ом|й))?[!.?\s]*", text.strip(), re.I)):
        return int(match.group(1))
    for stem, grade in ORDINALS.items():
        # Word forms like "в пятом классе", or short replies "в пятом".
        pattern = rf"\b(?:в\s+)?{stem}(?:ий|ый|ой|ем|ом|м|ьем|ем)\s*"
        if re.search(pattern + r"класс\w*", text, re.I):
            return grade
        if asked_grade and re.fullmatch(pattern + r"[.!?\s]*", text.strip(), re.I):
            return grade
    return None


def update_profile(profile: Profile, question: str, history: list[dict]) -> Profile:
    result: Profile = {**profile, "interests": list(profile.get("interests", []))}
    previous_answer = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
    grade = grade_from(question, previous_answer)
    if grade is not None:
        result["grade"] = grade
    if role := role_from(question):
        result["role"] = role
    elif grade is not None and not result.get("role"):
        result["role"] = "участник"
    if grade is not None and grade != profile.get("grade"):
        # A new class may mean a different child/changed context.
        result["prior_regional_bv"] = None
    if value := competition(question):
        result["competition"] = value
    if re.search(r"нет\s+(?:проекта|идеи)|пока\s+ничего\s+не\s+сделал|не знаю.{0,20}начать", question, re.I):
        result["project_stage"] = "no_project"
    elif re.search(r"(?:уже\s+)?(?:сделал[аи]?|собрал[аи]?|разработал[аи]?)\s+|готов\w*\s+(?:проект|прототип)", question, re.I):
        result["project_stage"] = "prototype"
    elif re.search(r"делаю\s+проект|работаю\s+над|разрабатываю|обучаю\s+модель", question, re.I):
        result["project_stage"] = "in_progress"
    elif re.search(r"есть\s+идея|придумал[аи]?\s+идею", question, re.I):
        result["project_stage"] = "idea"

    interest_reply = "?" in previous_answer and bool(re.search(r"интерес|нрав|увлека", previous_answer, re.I))
    if interest_reply or re.search(r"люблю|интересу|интересны|нрав|увлекаюсь|проект\s+по|сделал[аи]?", question, re.I):
        for name, pattern in INTERESTS.items():
            if re.search(pattern, question, re.I) and name not in result["interests"]:
                result["interests"].append(name)
    if re.search(r"региональн\w*\s+этап", previous_answer + " " + question, re.I):
        if re.search(r"никогда|не\s+участв|^нет[.!\s]*$", question, re.I):
            result["prior_regional_bv"] = False
        elif re.search(r"^да[.!\s]*$|уже\s+участв|раньше\s+участв", question, re.I):
            result["prior_regional_bv"] = True
    return result


def detect_intent(question: str, profile: Profile, previous_answer: str) -> str:
    if GREETING.fullmatch(question.strip()):
        return "greeting"
    if grade_from(question, previous_answer) is not None and "класс" in previous_answer.lower():
        return "trajectory"
    if re.search(r"дедлайн|когда|срок|регистрац|запис|заявк", question, re.I):
        return "registration"
    if re.search(r"сесси|подготов|консультац|практикум|эксперт", question, re.I):
        return "preparation"
    if re.search(r"класс|можно ли участвовать|какой конкурс|семейный трек", question, re.I):
        return "eligibility"
    if START_GOAL.search(question):
        return "trajectory"
    if re.search(r"проект|идея|направлен|эксперимент|люблю|интересу|интересны|нрав|увлекаюсь", question, re.I) or (
        profile.get("interests") and "?" in previous_answer
        and bool(re.search(r"интерес|нрав|увлека", previous_answer, re.I))
    ):
        return "project"
    return "faq"


def prepare_context(question: str, profile: Profile, history: list[dict], intent: str) -> QueryContext:
    previous_answer = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
    grade = grade_from(question, previous_answer)
    query_question = f"{grade} класс" if grade is not None and len(question.split()) <= 3 else question
    # Carry only known non-identifying profile fields forward when old turns leave the window.
    context_history = list(history)
    if profile.get("grade") and not any(GRADE.search(m["content"]) for m in history if m["role"] == "user"):
        role = profile.get("role")
        known = f"Я родитель, ребёнок в {profile['grade']} классе" if role == "родитель" else (
            f"Я наставник, ученик в {profile['grade']} классе" if role == "наставник" else f"Я в {profile['grade']} классе"
        )
        context_history = [{"role": "user", "content": known}] + context_history
    ctx = build_query_context(query_question, context_history)
    ctx = replace(ctx, grade=profile.get("grade"), role=profile.get("role") or ctx.role)
    if intent in {"trajectory", "eligibility", "project"} and not ctx.scope and profile.get("grade"):
        scope = "pro" if profile["grade"] < 7 else "bv" if profile["grade"] > 7 else "both"
        ctx = replace(ctx, scope=scope, query=ctx.query + " " + {"pro":"направления ПРО Большие вызовы","bv":"направления Большие вызовы","both":"БВ и ПРО БВ"}[scope])
    if intent in {"trajectory", "project", "eligibility"} and ctx.scope:
        ids = list(ctx.required_ids)
        if intent == "trajectory":
            ids += ["guide.overview"]
        if profile.get("grade") == 7 and ctx.scope == "both":
            ids += ["guide.compare", "bv.eligibility", "pro.eligibility"]
        if ctx.scope == "pro" and profile.get("interests"):
            ids += ["pro.directions"]
        if intent == "project" and profile.get("project_stage") == "prototype":
            ids += ["guide.project_ready"]
        ctx = replace(ctx, required_ids=tuple(dict.fromkeys(ids)))
    return ctx


def choose_next_step(profile: Profile, intent: str, chunks: list[dict]) -> str:
    if intent in {"trajectory", "eligibility"} and profile.get("grade") == 7 and profile.get("prior_regional_bv") is None:
        return "Если помогает выбрать конкурс, уточни прежнее участие в региональном этапе БВ."
    if intent == "trajectory" and not profile.get("interests"):
        return "Предложи выбрать интересующее направление и спроси об интересах, если это уместно."
    open_event = any(c.get("registration_deadline") and "открыт" in c.get("event_status", "") for c in chunks)
    if intent in {"preparation", "project", "registration"} and open_event:
        return "Если мероприятие подходит классу и задаче, предложи проверенный актуальный анонс, не путай его с конкурсной регистрацией."
    if intent == "project" and profile.get("project_stage") == "prototype":
        return "Предложи проверить результат или получить обратную связь эксперта, не обещая допуск."
    return "Ответь прямо. Предложи один подходящий следующий шаг, только если он полезен."


def build_dialogue_graph(vector_store: dict, generator: Callable[..., str],
                         mode: str = "hybrid", checkpointer=None):
    """Compile the real graph. The generator is injectable for offline tests."""
    def understand(state: DialogueState):
        history = state.get("history", [])
        profile = update_profile(state.get("profile", {}), state["question"], history)
        previous_answer = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
        intent = detect_intent(state["question"], profile, previous_answer)
        ctx = prepare_context(state["question"], profile, history, intent)
        needs_clarification = (
            intent == "trajectory" and profile.get("grade") is None
            and not SPECIFIC.search(state["question"])
            and not re.search(r"колледж|техникум|студент|курс", state["question"], re.I)
        )
        route = "greeting" if intent == "greeting" else "clarify" if needs_clarification else "retrieve"
        return {"profile": profile, "context": asdict(ctx), "intent": intent,
                "route": route, "trace": ["understand"], "results": [], "answer": "",
                "next_step": "", "llm_calls": 0}

    def direct(state: DialogueState):
        if state["route"] == "greeting":
            answer = "Привет! Продолжим? Расскажи, что сейчас интересно узнать о конкурсе или подготовке." if state["profile"].get("grade") else WELCOME
        elif state["profile"].get("role") in {"родитель", "наставник"}:
            answer = "Начать подготовку можно и без готового проекта. Подберём подходящий конкурс и ближайшие шаги. В каком классе учится ребёнок?"
        else:
            answer = "Здорово, что ты хочешь попробовать! Начать можно и без готового проекта. В каком ты классе? Так мы подберём подходящий конкурс и путь подготовки."
        return {"answer": answer, "trace": state["trace"] + [state["route"]]}

    def retrieve(state: DialogueState):
        ctx = QueryContext(**state["context"])
        results = retrieve_relevant_chunks(
            ctx.query, vector_store, mode=mode, scope=ctx.scope,
            required_ids=ctx.required_ids, today=date.fromisoformat(state["today"]),
        )
        return {"results": results, "trace": state["trace"] + ["retrieve"]}

    def plan(state: DialogueState):
        return {"next_step": choose_next_step(state["profile"], state["intent"], state["results"]),
                "trace": state["trace"] + ["plan"]}

    def generate(state: DialogueState):
        profile = state["profile"]
        facts = []
        if profile.get("project_stage"):
            facts.append(f"этап работы: {profile['project_stage']}")
        if profile.get("interests"):
            facts.append("интересы: " + ", ".join(profile["interests"]))
        if profile.get("prior_regional_bv") is not None:
            facts.append("ранее участие в региональном этапе БВ: " + ("да" if profile["prior_regional_bv"] else "нет"))
        guidance = state["next_step"] + (" Из диалога известно: " + "; ".join(facts) if facts else "")
        answer = generator(state["question"], state["results"], state.get("history", []),
                           QueryContext(**state["context"]), date.fromisoformat(state["today"]),
                           guidance=guidance)
        return {"answer": answer, "llm_calls": 1, "trace": state["trace"] + ["generate"]}

    def finish(state: DialogueState):
        history = state.get("history", []) + [
            {"role": "user", "content": state["question"]},
            {"role": "assistant", "content": state["answer"]},
        ]
        return {"history": history[-8:], "trace": state["trace"] + ["finish"]}

    graph = StateGraph(DialogueState)
    graph.add_node("understand", understand)
    graph.add_node("direct", direct)
    graph.add_node("retrieve", retrieve)
    graph.add_node("plan", plan)
    graph.add_node("generate", generate)
    graph.add_node("finish", finish)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges("understand", lambda s: s["route"],
                                {"greeting": "direct", "clarify": "direct", "retrieve": "retrieve"})
    graph.add_edge("direct", "finish")
    graph.add_edge("retrieve", "plan")
    graph.add_edge("plan", "generate")
    graph.add_edge("generate", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())


def run_turn(graph, thread_id: str, question: str, today: date | None = None) -> DialogueState:
    return graph.invoke(
        {"question": question, "today": (today or local_today()).isoformat()},
        {"configurable": {"thread_id": thread_id}},
    )
