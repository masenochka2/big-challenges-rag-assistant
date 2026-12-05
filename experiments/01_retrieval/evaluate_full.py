import argparse
import csv
import gc
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluate import MODELS, BM25, Encoder, clean, evaluate_ranking, original_keyword, rank, rrf
from corpus import load_cards

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS.update({
    "e5_base": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a", 512),
    "e5_large": ("intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", 512),
})
METHODS = [
    "keyword_overlap", "bm25", "char_tfidf", "minilm", "baseline_minilm_keyword",
    "e5", "e5_bm25_rrf", "e5_char_tfidf", "hybrid_reranker",
    "minilm_char_tfidf", "e5_base", "e5_large", "e5_large_char_tfidf",
    "e5_large_bm25_rrf", "ensemble_rrf", "e5_large_reranker",
]
METRICS = ["hit@3","hit@5","recall@3","recall@5","recall@10","precision@5",
           "mrr@10","ndcg@5","all_core@5","all_core@10"]


class FullEncoder(Encoder):
    def prepare(self, text, is_query=False):
        if self.name.startswith("e5"):
            return ("query: " if is_query else "passage: ") + text
        return text


def aggregate(results, methods):
    output = []
    for split in ("dev", "test", "all"):
        for subset, statuses in [
            ("answerable", {"answerable"}), ("partial", {"partial"}),
            ("covered", {"answerable", "partial"}),
        ]:
            for method in methods:
                selected = [r for r in results if r["method"] == method and
                            r["answer_status"] in statuses and (split == "all" or r["split"] == split)]
                if not selected:
                    continue
                sample = {"split": split, "subset": subset, "method": method, "n": len(selected)}
                for key in METRICS:
                    values = [r[key] for r in selected if r[key] is not None]
                    sample[key] = round(float(np.mean(values)), 4) if values else None
                sample["p50_ms"] = round(float(np.median([r["latency_ms"] for r in selected])), 2)
                sample["p95_ms"] = round(float(np.percentile([r["latency_ms"] for r in selected], 95)), 2)
                output.append(sample)
    return output


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", type=Path, default=ROOT/"data/raw_docs/big_challenges_nsk.md")
    parser.add_argument("--dataset", type=Path, default=ROOT/"data/evaluation/retrieval_dataset.jsonl")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/bv-models"))
    parser.add_argument("--output", type=Path, default=HERE/"runs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cards = load_cards(args.kb)
    ids = [c["id"] for c in cards]
    bodies = [clean(c["text"]) for c in cards]
    texts = [f"{c['title']}\n{b}" for c, b in zip(cards, bodies)]
    rows = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 150 and len(ids) == 93
    assert all(set(q["relevance"]) <= set(ids) for q in rows)
    methods = [m for m in METHODS if not args.skip_rerank or "reranker" not in m]

    # Protocol frozen before evaluating the held-out split.
    # No metadata pins, filtering, query rewriting, or LLM generation.
    bm25 = BM25(texts)
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True)
    sparse = tfidf.fit_transform(texts)
    scores = defaultdict(dict)
    timings = defaultdict(dict)
    ordering = defaultdict(dict)
    for i, q in enumerate(rows):
        query = q["question"]
        for name, run in (("bm25", lambda: bm25.score(query)),
                          ("char_tfidf", lambda: (sparse @ tfidf.transform([query]).T).toarray().ravel()),
                          ("keyword_overlap", lambda: original_keyword(query, cards, bodies))):
            start = time.perf_counter()
            scores[i][name] = run()
            ordering[i][name] = rank(scores[i][name], ids)
            timings[i][name] = (time.perf_counter()-start)*1000

    truncation, dimensions, indexing_ms = {}, {}, {}
    for model in ("minilm", "e5", "e5_base", "e5_large"):
        start = time.perf_counter()
        enc = FullEncoder(model, args.model_dir, args.threads)
        truncation[model] = enc.corpus_truncation(texts)
        matrix = enc.embedding(texts, batch=4 if model == "e5_large" else 8)
        dimensions[model] = matrix.shape[1]
        indexing_ms[model] = round((time.perf_counter()-start)*1000, 2)
        print(f"Indexed {model}: {matrix.shape}, {indexing_ms[model]/1000:.1f}s, {truncation[model]}", flush=True)
        enc.embedding(["Что такое Большие вызовы?"], is_query=True)
        # Sequential model sessions avoid retaining four independent ONNX graphs in memory.
        for i, q in enumerate(rows):
            start = time.perf_counter()
            vec = enc.embedding([q["question"]], is_query=True)[0]
            scores[i][model] = matrix @ vec
            ordering[i][model] = rank(scores[i][model], ids)
            timings[i][model] = (time.perf_counter()-start)*1000
            if (i+1) % 50 == 0:
                print(f"{model}: {i+1}/{len(rows)}", flush=True)
        del enc, matrix
        gc.collect()

    for i, q in enumerate(rows):
        s, t, o = scores[i], timings[i], ordering[i]
        for name, dense, lexical in (
            ("baseline_minilm_keyword", "minilm", "keyword_overlap"),
            ("minilm_char_tfidf", "minilm", "char_tfidf"),
            ("e5_char_tfidf", "e5", "char_tfidf"),
            ("e5_large_char_tfidf", "e5_large", "char_tfidf"),
        ):
            start = time.perf_counter()
            o[name] = rank(.75*s[dense]+.25*s[lexical], ids)
            t[name] = t[dense]+t[lexical]+(time.perf_counter()-start)*1000
        for name, dense in (("e5_bm25_rrf", "e5"), ("e5_large_bm25_rrf", "e5_large")):
            start = time.perf_counter()
            o[name] = rank(rrf(o[dense], o["bm25"], len(ids)), ids)
            t[name] = t[dense]+t["bm25"]+(time.perf_counter()-start)*1000
        start = time.perf_counter()
        combined = np.zeros(len(ids))
        for sub in ("minilm", "e5_large", "char_tfidf"):
            for j, index in enumerate(o[sub], 1):
                combined[index] += 1/(60+j)
        o["ensemble_rrf"] = rank(combined, ids)
        t["ensemble_rrf"] = sum(t[sub] for sub in ("minilm","e5_large","char_tfidf"))+(time.perf_counter()-start)*1000

    if not args.skip_rerank:
        reranker = FullEncoder("reranker", args.model_dir, args.threads)
        reranker.rerank("Что такое конкурс?", [texts[0]])
        # Evaluate both candidate generators with the identical cross-encoder.
        # The old experiment reranked top 15 E5+BM25 candidates; the new one
        # reranks top 15 E5-large+BM25. Keep the candidate count fixed.
        for i, q in enumerate(rows):
            o, t = ordering[i], timings[i]
            for name, parent in (("hybrid_reranker","e5_bm25_rrf"), ("e5_large_reranker","e5_large_bm25_rrf")):
                start = time.perf_counter()
                initial = o[parent]
                candidates = initial[:15]
                reranked = reranker.rerank(q["question"], [texts[j] for j in candidates])
                order = sorted(range(len(candidates)), key=lambda j: (-float(reranked[j]), ids[candidates[j]]))
                o[name] = [candidates[j] for j in order]+initial[15:]
                t[name] = t[parent]+(time.perf_counter()-start)*1000
            if (i+1)%10 == 0:
                print(f"Reranking: {i+1}/{len(rows)}", flush=True)
        del reranker
        gc.collect()

    results = []
    for i, q in enumerate(rows):
        for method in methods:
            order = ordering[i][method]
            results.append({
                "question_id": q["question_id"], "question": q["question"], "split": q["split"], "topic": q["topic"],
                "answer_status": q["answer_status"], "method": method,
                **evaluate_ranking(order, q, ids), "latency_ms": timings[i][method],
                "top10": [ids[j] for j in order[:10]], "core_ids": q["core_ids"],
            })
    metrics = aggregate(results, methods)
    write_csv(args.output/"metrics.csv", metrics)
    with (args.output/"rankings.jsonl").open("w", encoding="utf-8") as file:
        for record in results:
            file.write(json.dumps(record, ensure_ascii=False)+"\n")
    config = {
        "kb_sha256": hashlib.sha256(args.kb.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "cards": len(ids), "query_count": len(rows),
        "status_counts": dict(Counter(q["answer_status"] for q in rows)),
        "split_counts": dict(Counter(q["split"] for q in rows)),
        "truncation": truncation, "dimensions": dimensions, "indexing_ms_including_model_load": indexing_ms,
        "threads": args.threads, "methods": methods,
        "models": {name: {"repo": repo, "revision": rev, "file": "onnx/model_qint8_avx512_vnni.onnx",
                           "max_length": limit} for name,(repo,rev,limit) in MODELS.items()},
        "rrf_k": 60, "reranking_candidates": 15, "bm25_k1": 1.5, "bm25_b": 0.75,
        "dense_lexical_weights": [0.75,0.25], "label_status": "provisional",
        "knowledge_as_of": "2026-12-04",
    }
    (args.output/"config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Finished", len(results), "rankings")
    for x in metrics:
        if x["split"]=="test" and x["subset"]=="answerable":
            print(x["method"], x["recall@5"], x["hit@5"], x["ndcg@5"], x["p50_ms"])


if __name__ == "__main__":
    raise SystemExit("Use run_offline.py to execute the benchmark.")
