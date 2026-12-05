import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from corpus import load_cards

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
               "e8f8c211226b894fcb81acc59f3b34ba3efd5f42", 128),
    "e5": ("intfloat/multilingual-e5-small",
           "614241f622f53c4eeff9890bdc4f31cfecc418b3", 512),
    "reranker": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                 "1427fd652930e4ba29e8149678df786c240d8825", 512),
}


def clean(text):
    # The complete cards (including original sources) remain available for citations.
    text = re.sub(r"(?m)^(?:Источник|Источники|Дополнительно):.*$", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    return text.strip()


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


class Encoder:
    def __init__(self, name, directory, threads):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.name = name
        self.limit = MODELS[name][2]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory/name/"model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(directory/name/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.limit)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.inputs = {x.name for x in self.session.get_inputs()}

    def run(self, texts):
        enc = self.tokenizer.encode_batch(texts)
        mask = np.array([x.attention_mask for x in enc], dtype=np.int64)
        values = {
            "input_ids": np.array([x.ids for x in enc], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([x.type_ids for x in enc], dtype=np.int64),
        }
        output = self.session.run(None, {k: v for k, v in values.items() if k in self.inputs})[0]
        return output, mask

    def prepare(self, text, is_query=False):
        if self.name == "e5":
            return ("query: " if is_query else "passage: ") + text
        return text

    def embedding(self, texts, is_query=False, batch=8):
        out = []
        texts = [self.prepare(t, is_query) for t in texts]
        for i in range(0, len(texts), batch):
            hidden, mask = self.run(texts[i:i+batch])
            pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            out.append((pooled/np.maximum(norms, 1e-12)).astype(np.float32))
        return np.vstack(out)

    def corpus_truncation(self, texts):
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        lengths = [len(self.tokenizer.encode(self.prepare(t)).ids) for t in texts]
        self.tokenizer.enable_truncation(max_length=self.limit)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        return {"max_length": self.limit, "truncated_cards": sum(x>self.limit for x in lengths),
                "median_tokens": float(np.median(lengths)), "max_tokens": max(lengths)}

    def rerank(self, query, texts):
        scores = []
        # Cross-encoder sees the query and passage together, unlike the bi-encoder.
        for start in range(0, len(texts), 8):
            out, _ = self.run([(query, text) for text in texts[start:start+8]])
            scores.extend(np.asarray(out).reshape(-1).tolist())
        assert len(scores) == len(texts)
        return np.array(scores)


def original_keyword(query, cards, bodies):
    def tokenize(text):
        return set(re.findall(r"[a-zа-яё0-9]{2,}", text.lower()))
    q = tokenize(query)
    if not q:
        return np.zeros(len(cards))
    return np.array([0.6*len(q & tokenize(c["title"]))/len(q)
                     +0.4*len(q & tokenize(body))/len(q) for c, body in zip(cards, bodies)])


def rank(scores, ids):
    return sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))


def rrf(a, b, n, k=60):
    out = np.zeros(n)
    for ordering in (a, b):
        for j, i in enumerate(ordering, 1):
            out[i] += 1/(k+j)
    return out


def evaluate_ranking(order, q, ids):
    core = set(q["core_ids"])
    rel = q["relevance"]
    keys = [ids[i] for i in order]
    grades = [rel.get(x, 0) for x in keys]
    scores = {}
    for k in (1, 3, 5, 10):
        retrieved = set(keys[:k])
        scores[f"hit@{k}"] = float(bool(core & retrieved)) if core else None
        scores[f"recall@{k}"] = len(core & retrieved)/len(core) if core else None
        scores[f"all_core@{k}"] = float(core <= retrieved) if core else None
        scores[f"precision@{k}"] = len(core & retrieved)/k if core else None
        gains = sum((2**g-1)/math.log2(i+2) for i, g in enumerate(grades[:k]))
        ideal = sum((2**g-1)/math.log2(i+2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:k]))
        scores[f"ndcg@{k}"] = gains/ideal if ideal else None
    scores["mrr@10"] = next((1/i for i, key in enumerate(keys[:10], 1) if key in core), 0.0) if core else None
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", type=Path, default=ROOT/"data/raw_docs/big_challenges_nsk.md")
    parser.add_argument("--dataset", type=Path, default=ROOT/"data/evaluation/retrieval_dataset.jsonl")
    parser.add_argument("--model-dir", type=Path, default=Path("/tmp/bv-models"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path, default=HERE/"runs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--reranker", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cards = load_cards(args.kb)
    ids = [c["id"] for c in cards]
    bodies = [clean(c["text"]) for c in cards]
    texts = [f"{c['title']}\n{b}" for c, b in zip(cards, bodies)]
    rows = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines()]
    queries = [q for q in rows if q["split"] == args.split]
    assert all(set(q["relevance"]) <= set(ids) for q in queries)

    # No ID pins, metadata filtering, query expansion, or LLM generation.
    bm25 = BM25(texts)
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True)
    sparse_matrix = tfidf.fit_transform(texts)
    encoders, matrices, truncation = {}, {}, {}
    if not args.lexical_only:
        for name in ("minilm", "e5"):
            start = time.perf_counter()
            enc = Encoder(name, args.model_dir, args.threads)
            truncation[name] = enc.corpus_truncation(texts)
            matrices[name] = enc.embedding(texts)
            encoders[name] = enc
            print(f"Indexed {name}: {truncation[name]}, {time.perf_counter()-start:.1f}s", flush=True)
        if args.reranker:
            encoders["reranker"] = Encoder("reranker", args.model_dir, args.threads)
        for name in ("minilm", "e5"):
            encoders[name].embedding(["Что такое Большие вызовы?"], is_query=True)
        if "reranker" in encoders:
            encoders["reranker"].rerank("Что такое конкурс?", [texts[0]])

    results = []
    for q in queries:
        query = q["question"]
        times = {}
        start = time.perf_counter()
        bm = bm25.score(query)
        bm_order = rank(bm, ids)
        times["bm25"] = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        tf = (sparse_matrix @ tfidf.transform([query]).T).toarray().ravel()
        tf_order = rank(tf, ids)
        times["char_tfidf"] = (time.perf_counter()-start)*1000
        rankings = {"bm25": bm_order, "char_tfidf": tf_order}
        start = time.perf_counter()
        kw = original_keyword(query, cards, bodies)
        rankings["keyword_overlap"] = rank(kw, ids)
        times["keyword_overlap"] = (time.perf_counter()-start)*1000
        dense = {}
        for name in ("minilm", "e5"):
            if name not in encoders:
                continue
            start = time.perf_counter()
            vec = encoders[name].embedding([query], is_query=True)[0]
            dense[name] = matrices[name] @ vec
            rankings[name] = rank(dense[name], ids)
            times[name] = (time.perf_counter()-start)*1000
        if "minilm" in dense:
            start = time.perf_counter()
            rankings["baseline_minilm_keyword"] = rank(.75*dense["minilm"]+.25*kw, ids)
            times["baseline_minilm_keyword"] = times["minilm"]+times["keyword_overlap"]+(time.perf_counter()-start)*1000
        if "e5" in dense:
            start = time.perf_counter()
            rankings["e5_bm25_rrf"] = rank(rrf(rankings["e5"], bm_order, len(ids)), ids)
            times["e5_bm25_rrf"] = times["e5"]+times["bm25"]+(time.perf_counter()-start)*1000
            start = time.perf_counter()
            rankings["e5_char_tfidf"] = rank(.75*dense["e5"]+.25*tf, ids)
            times["e5_char_tfidf"] = times["e5"]+times["char_tfidf"]+(time.perf_counter()-start)*1000
            if "reranker" in encoders:
                start = time.perf_counter()
                initial = rankings["e5_bm25_rrf"]
                candidates = initial[:15]
                reranked = encoders["reranker"].rerank(query, [texts[i] for i in candidates])
                order = sorted(range(len(candidates)), key=lambda i: (-float(reranked[i]), ids[candidates[i]]))
                rankings["hybrid_reranker"] = [candidates[i] for i in order]+initial[15:]
                times["hybrid_reranker"] = times["e5_bm25_rrf"]+(time.perf_counter()-start)*1000

        for method, ordering in rankings.items():
            results.append({
                "question_id": q["question_id"], "question": query, "topic": q["topic"],
                "answer_status": q["answer_status"], "method": method,
                **evaluate_ranking(ordering, q, ids), "latency_ms": times[method],
                "top10": [ids[i] for i in ordering[:10]], "core_ids": q["core_ids"],
            })
        if len(results) % (len(rankings)*10) == 0:
            print(f"Evaluated {len(results)//len(rankings)}/{len(queries)} questions", flush=True)

    def aggregate(subset):
        out = []
        for method in dict.fromkeys(r["method"] for r in results):
            selected = [r for r in results if r["method"] == method and r["answer_status"] in subset]
            if not selected:
                continue
            sample = {"method": method, "n": len(selected)}
            for key in ["hit@3","hit@5","recall@3","recall@5","recall@10","precision@5","mrr@10","ndcg@5","all_core@5","all_core@10"]:
                values = [r[key] for r in selected if r[key] is not None]
                sample[key] = round(float(np.mean(values)), 4) if values else None
            sample["p50_ms"] = round(float(np.median([r["latency_ms"] for r in selected])), 2)
            sample["p95_ms"] = round(float(np.percentile([r["latency_ms"] for r in selected],95)), 2)
            out.append(sample)
        return out

    metrics = aggregate({"answerable"})
    partial = aggregate({"partial"})
    for name, data in [("metrics", metrics), ("partial_metrics", partial)]:
        if data:
            with (args.output/f"{args.split}_{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
    with (args.output/f"{args.split}_rankings.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False)+"\n")
    config = {
        "kb_sha256": hashlib.sha256(args.kb.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "cards": len(ids), "split": args.split, "query_count": len(queries),
        "status_counts": dict(Counter(q["answer_status"] for q in queries)),
        "truncation": truncation, "threads": args.threads,
        "models": {name: {"repo": MODELS[name][0], "revision": MODELS[name][1],
                           "file": "onnx/model_qint8_avx512_vnni.onnx",
                           "max_length": MODELS[name][2]} for name in encoders},
        "rrf_k": 60, "reranking_candidates": 15, "bm25_k1": 1.5, "bm25_b": 0.75,
        "weights": {"baseline": [0.75,0.25], "e5_char_tfidf":[0.75,0.25]},
        "label_status": "provisional", "date": "2026-12-04",
    }
    (args.output/f"{args.split}_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit("Use run_offline.py to execute the benchmark.")
