from pathlib import Path

from .corpus import index_text, load_cards
from .encoder import Encoder
from .lexical import lexical_vectorizer, tfidf_scores
from .scoring import hybrid_scores, rank


class HybridRetriever:
    def __init__(self, cards, encoder, batch=4):
        if not cards:
            raise ValueError("No knowledge cards")
        self.cards = list(cards)
        self.ids = [card["id"] for card in self.cards]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate knowledge card IDs")
        self.encoder = encoder
        texts = [index_text(card) for card in self.cards]
        self.vectorizer = lexical_vectorizer()
        self.sparse = self.vectorizer.fit_transform(texts)
        self.embeddings = encoder.embedding(texts, batch=batch)

    @classmethod
    def from_directory(cls, docs_dir: Path, model_dir: Path, threads=4):
        cards = []
        for path in sorted(docs_dir.glob("*.md")):
            cards.extend(dict(card, source=path.name) for card in load_cards(path))
        return cls(cards, Encoder("e5_large", model_dir, threads))

    def search(self, query: str, top_k=5):
        if not query.strip() or top_k <= 0:
            return []
        query_vector = self.encoder.embedding([query], is_query=True)[0]
        dense = self.embeddings @ query_vector
        lexical = tfidf_scores(self.sparse, self.vectorizer, query)
        fused = hybrid_scores(dense, lexical)
        results = []
        for i in rank(fused, self.ids)[:top_k]:
            card = self.cards[i]
            results.append({
                **card,
                "chunk_id": card["id"],
                "score": float(fused[i]),
                "semantic_score": float(dense[i]),
                "keyword_score": float(lexical[i]),
            })
        return results
