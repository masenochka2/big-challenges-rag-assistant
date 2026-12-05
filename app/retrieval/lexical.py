import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def tokens(text):
    return re.findall(r"(?u)\b[\w]+\b", text.lower().replace("ё", "е"))


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.counters = [Counter(tokens(t)) for t in texts]
        self.lengths = np.array([sum(c.values()) for c in self.counters])
        self.mean = self.lengths.mean()
        df = Counter(term for c in self.counters for term in c)
        n = len(texts)
        self.idf = {term: math.log(1 + (n-freq+0.5)/(freq+0.5)) for term, freq in df.items()}
        self.k1, self.b = k1, b

    def score(self, query):
        out = np.zeros(len(self.counters))
        norm = self.k1 * (1-self.b+self.b*self.lengths/self.mean)
        for word in set(tokens(query)):
            if word not in self.idf:
                continue
            freq = np.array([c[word] for c in self.counters])
            out += self.idf[word] * freq * (self.k1+1)/(freq+norm)
        return out


def original_keyword(query, cards, bodies):
    def tokenize(text):
        return set(re.findall(r"[a-zа-яё0-9]{2,}", text.lower()))
    q = tokenize(query)
    if not q:
        return np.zeros(len(cards))
    return np.array([0.6*len(q & tokenize(c["title"]))/len(q)
                     +0.4*len(q & tokenize(body))/len(q) for c, body in zip(cards, bodies)])


def lexical_vectorizer():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)


def tfidf_scores(matrix, vectorizer, query):
    return (matrix @ vectorizer.transform([query]).T).toarray().ravel()
