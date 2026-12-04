from dataclasses import dataclass
import re


@dataclass(frozen=True)
class QueryContext:
    query: str
    scope: str | None
    grade: int | None
    role: str | None
    required_ids: tuple[str, ...] = ()


PRO = re.compile(r"\bпро\s+(?:бв|больш(?:ие|их)\s+вызов\w*)\b", re.I)
BV = re.compile(r"\b(?:бв|больш(?:ие|их|им|ими)\s+вызов\w*|основн\w*\s+конкурс\w*)\b", re.I)
GRADE = re.compile(r"(?<!\d)(1[01]|[1-9])\s*(?:-\s?(?:й|м|ом|го)\s*)?класс\w*", re.I)
DOMAIN = re.compile(r"проект|участв|конкурс|регистрац|заявк|защит|сесс|подготов|направлен|тестир|дедлайн|срок|наставник|консультац|запис|эксперимент|класс|колледж|техникум|семейный|альтаир", re.I)
FOLLOWUP = re.compile(r"^(?:а\s+(?:если|мне|для|туда|там|это|в\s+\d|можно|когда|где|что|как|сколько)|тогда|и\s+что|это|туда|там)\b", re.I)
SHORT_ACTION = re.compile(r"^(?:а\s+)?(?:как|где|когда|куда)\s+(?:мне\s+)?(?:записа\w*|зарегистрирова\w*|попа\w*|присоедини\w*)[?!.\s]*$", re.I)
GREETING = re.compile(r"^(?:привет|здравствуй(?:те)?|добрый\s+(?:день|вечер)|доброе\s+утро|хай)[!.,\s]*$", re.I)


def pro_mentions(text: str) -> list:
    matches = []
    for match in PRO.finditer(text):
        # "расскажи про БВ" is usually a preposition, not the name of ПРО БВ.
        if match.group().startswith("ПРО"):
            matches.append(match)
            continue
        prefix = text[:match.start()].lower().rstrip()
        if re.search(r"(?:расскаж\w*|узна\w*|говор\w*|вопрос|информаци\w*|прочита\w*)$", prefix):
            continue
        matches.append(match)
    return matches


def competition(text: str) -> str | None:
    mentions = pro_mentions(text)
    rest = text
    for match in reversed(mentions):
        rest = rest[:match.start()] + rest[match.end():]
    pro = bool(mentions)
    bv = bool(BV.search(rest))
    if pro and bv:
        return "both"
    if pro:
        return "pro"
    if bv:
        return "bv"
    return None


def expand_aliases(text: str) -> str:
    for match in reversed(pro_mentions(text)):
        if re.search(r"\bбв\b", match.group(), re.I):
            text = text[:match.start()] + "ПРО Большие вызовы" + text[match.end():]
    return re.sub(r"\bБВ\b", "Большие вызовы", text, flags=re.I)


def role_from(text: str) -> str | None:
    if re.search(r"\b(?:я\s+(?:мама|папа|родитель)|мой\s+(?:сын|реб[её]нок)|моя\s+дочь|наш\s+реб[её]нок)\b", text, re.I):
        return "родитель"
    if re.search(r"\b(?:я\s+(?:педагог|учитель|наставник)|мои\s+ученики|у\s+меня\s+ученик)\b", text, re.I):
        return "наставник"
    if re.search(r"\b(?:я\s+(?:учусь|школьник|школьница|студент)|мне\s+\d+\s+лет)\b", text, re.I):
        return "участник"
    return None


def build_query_context(question: str, history: list[dict] | None = None) -> QueryContext:
    history = history or []
    user_messages = [m["content"] for m in history if m.get("role") == "user"]
    current = question.strip()
    explicit = competition(current)
    previous_focus = None
    grade = None
    role = None
    for message in user_messages + [current]:
        if (match := GRADE.search(message)):
            grade = int(match.group(1))
        if (value := role_from(message)):
            role = value
        if (value := competition(message)):
            previous_focus = value
    # Short reply to a direct question about class, e.g. "7" or "а в 7?".
    last_assistant = next((m["content"] for m in reversed(history) if m.get("role") == "assistant"), "")
    if re.search(r"класс", last_assistant, re.I):
        if (match := re.fullmatch(r"(?:а\s+в\s+)?(1[01]|[1-9])[?!.\s]*", current, re.I)):
            grade = int(match.group(1))
    reply_to_assistant = bool(re.search(r"класс|интерес|увлека|иде[яюи]|проект|участв", last_assistant, re.I)
                              and "?" in last_assistant and len(current.split()) <= 8
                              and not current.endswith("?"))
    followup = reply_to_assistant or bool(FOLLOWUP.match(current)) or bool(SHORT_ACTION.fullmatch(current)) or bool(re.fullmatch(r"\d{1,2}[?!.\s]*", current))
    domain = bool(DOMAIN.search(current)) or bool(explicit)
    if not (followup or domain):
        return QueryContext(current, None, grade, role)

    scope = explicit or previous_focus
    # In a 7th-grade eligibility conversation, a reply about prior BV
    # participation is evidence for choosing either contest, not a topic switch.
    eligibility_reply = grade == 7 and bool(re.search(r"раньше|никогда|не\s+участв|уже\s+участв", current, re.I))
    if eligibility_reply:
        scope = "both"
    if not scope and grade is not None:
        scope = "pro" if grade <= 6 else "bv" if grade >= 8 else "both"
    # If grade changes to another age bracket and user didn't name a contest, don't
    # silently exclude the alternative.
    if GRADE.search(current) and not explicit and grade is not None:
        scope = "both" if grade == 7 or previous_focus else scope

    parts = [current]
    if followup and not explicit and user_messages:
        # Keep the closest meaningful user query, not unrelated short messages.
        anchor = next((m for m in reversed(user_messages) if DOMAIN.search(m) and not SHORT_ACTION.fullmatch(m.strip()) and not FOLLOWUP.match(m.strip())), user_messages[-1])
        if anchor != current:
            parts.append(anchor)
    if scope and not explicit and not competition(" ".join(parts)):
        parts.append({"bv": "Большие вызовы", "pro": "ПРО Большие вызовы", "both": "БВ и ПРО БВ"}[scope])
    if grade is not None and not GRADE.search(current):
        parts.append(f"{grade} класс")
    if role and role != "участник":
        parts.append(role)
    query = " ".join(parts)
    ids = []
    # Keep critical rule/date cards available even if semantic ranking misses them.
    # This is contextual routing, not a component of the retrieval score.
    if grade == 7 and scope == "both" and (eligibility_reply or re.search(r"участв|выбр|класс|можно", current, re.I) or reply_to_assistant):
        ids += ["guide.compare", "bv.eligibility", "pro.eligibility"]
    context_text = query.lower()
    session = bool(re.search(r"сесси|декабр", context_text))
    timing = bool(re.search(r"срок|когда|регистрац|заявк|запис|сейчас|дедлайн|ближайш|открыт", context_text))
    if scope != "pro" and ((session and timing) or
            (timing and re.search(r"подготов|консультац|мероприят", context_text))):
        ids += ["prep.dec2026", "prep.december"]
    if scope == "bv" and grade is not None and grade >= 7 and re.search(r"доработ|есть\s+(?:проект|идея)|хочу\s+подготов", current, re.I):
        ids += ["prep.dec2026", "prep.december"]
    if scope == "bv" and session and re.search(r"заявк\w*\s+на\s+конкурс|регистрац\w*\s+на\s+конкурс", current, re.I):
        ids.append("bv.registration")
    if scope == "pro" and timing:
        ids.append("pro.season2026")
    if scope == "bv" and not session and re.search(r"регистрац|заявк|дедлайн", current, re.I):
        ids.append("bv.registration")
    if re.search(r"что такое|расскажи", current, re.I):
        if scope == "pro":
            ids.append("pro.overview")
        elif scope == "bv":
            ids.append("bv.overview")
    if re.search(r"семейн", current, re.I):
        ids.append("pro.directions")
    return QueryContext(expand_aliases(query), scope, grade, role, tuple(dict.fromkeys(ids)))
