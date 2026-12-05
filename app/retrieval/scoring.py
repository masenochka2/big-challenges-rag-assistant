import numpy as np


def rank(scores, ids):
    return sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))


def rrf(a, b, n, k=60):
    out = np.zeros(n)
    for ordering in (a, b):
        for j, i in enumerate(ordering, 1):
            out[i] += 1/(k+j)
    return out


def hybrid_scores(dense, lexical):
    return .75 * dense + .25 * lexical
