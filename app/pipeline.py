import hashlib
from dataclasses import dataclass
from pathlib import Path

from retrieval.artifacts import validate_model_dir
from retrieval.retriever import HybridRetriever


@dataclass(frozen=True)
class RetrievalSettings:
    mode: str
    model_dir: Path
    threads: int
    top_k: int
    min_score: float | None

    @classmethod
    def from_settings(cls, project_root, get_setting):
        mode = get_setting("RAG_RETRIEVER", "legacy")
        if mode not in {"legacy", "e5_large_int8"}:
            raise ValueError("RAG_RETRIEVER must be legacy or e5_large_int8")
        model_dir = Path(get_setting("RAG_MODEL_DIR", str(project_root / "models"))).expanduser()
        if not model_dir.is_absolute():
            model_dir = project_root / model_dir
        threads = int(get_setting("RAG_THREADS", "4"))
        if threads < 1:
            raise ValueError("RAG_THREADS must be positive")
        # E5 scores and the old MiniLM score threshold are not comparable.
        default_score = "0.18" if mode == "legacy" else None
        raw_score = get_setting("RAG_MIN_SCORE", default_score)
        min_score = None if raw_score is None else float(raw_score)
        if min_score is not None and not 0 <= min_score <= 1:
            raise ValueError("RAG_MIN_SCORE must lie in [0, 1]")
        return cls(mode, model_dir, threads, 3 if mode == "legacy" else 5, min_score)


class LegacyRetriever:
    def __init__(self, docs_dir):
        from rag import build_vector_store
        self.store = build_vector_store(docs_dir)

    def search(self, query, top_k=3):
        from rag import retrieve_relevant_chunks
        return retrieve_relevant_chunks(query, self.store, top_k=top_k)


def build_retriever(docs_dir, mode, model_dir, threads):
    if mode == "legacy":
        return LegacyRetriever(docs_dir)
    if mode == "e5_large_int8":
        validate_model_dir(model_dir)
        return HybridRetriever.from_directory(docs_dir, model_dir, threads=threads)
    raise ValueError(f"Unsupported retrieval mode: {mode}")


def knowledge_revision(docs_dir):
    digest = hashlib.sha256()
    for path in sorted(docs_dir.glob("*.md")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def has_candidates(results, min_score):
    return bool(results) and (min_score is None or results[0]["score"] >= min_score)
