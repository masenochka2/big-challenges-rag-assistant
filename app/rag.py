from datetime import date
import json
import os
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo
from datetime import datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
BASELINE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def local_today() -> date:
    return datetime.now(ZoneInfo("Asia/Novosibirsk")).date()


def load_markdown_documents(docs_dir: Path) -> list[dict]:
    documents = [
        {"source": path.name, "text": path.read_text(encoding="utf-8")}
        for path in sorted(docs_dir.glob("*.md"))
    ]
    if not documents:
        raise FileNotFoundError(f"В {docs_dir} нет Markdown-документов")
    return documents


def build_chunks(documents: list[dict]) -> list[dict]:
    chunks = []
    ids = set()
    for doc in documents:
        for section in re.split(r"^##\s+", doc["text"], flags=re.MULTILINE)[1:]:
            title, _, rest = section.partition("\n")
            match = re.match(r"\s*<!--\s*(\{.*?\})\s*-->", rest, flags=re.DOTALL)
            if not match:
                raise ValueError(f"У раздела {title} нет метаданных")
            meta = json.loads(match.group(1))
            for key in ("id", "source_url", "scope", "season", "checked_at"):
                if not meta.get(key):
                    raise ValueError(f"{title}: нет поля {key}")
            if meta["id"] in ids:
                raise ValueError(f"Повторный id: {meta['id']}")
            ids.add(meta["id"])
            chunks.append({
                **meta, "chunk_id": meta["id"], "source": doc["source"],
                "title": title.strip(), "text": rest[match.end():].strip(),
            })
    if not chunks:
        raise ValueError("База знаний пуста")
    return chunks


def active_on(chunk: dict, today: date) -> bool:
    # Date-specific announcements disappear from current retrieval when the event ends.
    return not chunk.get("valid_until") or today <= date.fromisoformat(chunk["valid_until"])


def event_status(chunk: dict, today: date) -> str:
    deadline = chunk.get("registration_deadline")
    if not deadline:
        return ""
    if today <= date.fromisoformat(deadline):
        return "Приём заявок открыт по этому анонсу"
    if chunk.get("event_start") and today < date.fromisoformat(chunk["event_start"]):
        return "Приём заявок завершён, мероприятие ещё не началось"
    if active_on(chunk, today):
        return "Мероприятие идёт, приём заявок завершён"
    return "Мероприятие завершено"


def embedding_input(text: str, model_name: str, query: bool = False) -> str:
    if "e5" in model_name.lower():
        return ("query: " if query else "passage: ") + text
    return text


def build_vector_store(docs_dir: Path, model_name: str | None = None,
                       model: Any = None, dense: bool = True) -> dict:
    chunks = build_chunks(load_markdown_documents(docs_dir))
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    lexical = vectorizer.fit_transform(texts)
    model_name = model_name or os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MODEL)
    embeddings = None
    if dense:
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
        embeddings = np.asarray(model.encode(
            [embedding_input(t, model_name) for t in texts],
            normalize_embeddings=True, show_progress_bar=False,
        ))
    return {"chunks": chunks, "model": model, "model_name": model_name,
            "embeddings": embeddings, "vectorizer": vectorizer, "lexical": lexical}


def retrieve_relevant_chunks(query: str, vector_store: dict, top_k: int = 4,
                             mode: str = "hybrid", semantic_weight: float = 0.75,
                             scope: str | None = None, today: date | None = None,
                             required_ids: tuple[str, ...] = ()) -> list[dict]:
    if mode not in {"hybrid", "dense", "lexical"}:
        raise ValueError(f"Неизвестный режим: {mode}")
    if not 0 <= semantic_weight <= 1:
        raise ValueError("semantic_weight должен быть между 0 и 1")
    if top_k <= 0 or not query.strip():
        return []
    today = today or local_today()
    chunks = vector_store["chunks"]
    lexical = cosine_similarity(
        vector_store["vectorizer"].transform([query]), vector_store["lexical"]
    )[0]
    semantic = np.zeros(len(chunks))
    if mode != "lexical":
        if vector_store["embeddings"] is None:
            raise ValueError("Для dense/hybrid нужен энкодер")
        query_embedding = vector_store["model"].encode(
            [embedding_input(query, vector_store["model_name"], query=True)],
            normalize_embeddings=True, show_progress_bar=False,
        )
        semantic = cosine_similarity(query_embedding, vector_store["embeddings"])[0]
    if mode == "lexical":
        scores = lexical
    elif mode == "dense":
        scores = semantic
    else:
        scores = semantic_weight * semantic + (1 - semantic_weight) * lexical

    allowed = [
        i for i,c in enumerate(chunks)
        if active_on(c, today) and (scope not in {"bv","pro"} or c["scope"] in {scope,"both"})
        and (mode != "lexical" or scores[i] > 0)
    ]
    ranked = sorted(allowed, key=lambda i: (-scores[i], chunks[i]["chunk_id"]))
    # Explicit contextual rules add relevant verified cards; preserve pure ranking
    # when required_ids is empty, e.g. for retrieval experiments.
    eligible = {c["id"]: i for i,c in enumerate(chunks) if active_on(c, today)
                and (scope not in {"bv","pro"} or c["scope"] in {scope,"both"})}
    pinned = [eligible[k] for k in required_ids if k in eligible]
    ranked = pinned + [i for i in ranked if i not in pinned]
    return [
        {**chunks[i], "score": float(scores[i]), "semantic_score": float(semantic[i]),
         "keyword_score": float(lexical[i]), "event_status": event_status(chunks[i], today),
         "routed": i in pinned}
        for i in ranked[:top_k]
    ]
