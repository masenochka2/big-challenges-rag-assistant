import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from evaluate_full import write_csv

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results/full_v2"
NAMES = {
    "keyword_overlap": "Пересечение ключевых слов",
    "bm25": "BM25",
    "char_tfidf": "Char TF-IDF",
    "minilm": "MiniLM",
    "baseline_minilm_keyword": "Baseline: MiniLM + keywords",
    "e5": "E5-small",
    "e5_bm25_rrf": "E5-small + BM25 (RRF)",
    "e5_char_tfidf": "E5-small + TF-IDF",
    "hybrid_reranker": "E5-small + BM25 + reranker",
    "minilm_char_tfidf": "MiniLM + TF-IDF",
    "e5_base": "E5-base",
    "e5_large": "E5-large",
    "e5_large_char_tfidf": "E5-large + TF-IDF",
    "e5_large_bm25_rrf": "E5-large + BM25 (RRF)",
    "ensemble_rrf": "MiniLM + E5-large + TF-IDF (RRF)",
    "e5_large_reranker": "E5-large + BM25 + reranker",
}
BASE = "baseline_minilm_keyword"


def main():
    global RESULTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS)
    RESULTS = parser.parse_args().results
    metrics = list(csv.DictReader((RESULTS/"metrics.csv").open()))
    rows = [json.loads(l) for l in (RESULTS/"rankings.jsonl").read_text().splitlines()]
    config = json.loads((RESULTS/"config.json").read_text())
    methods = config["methods"]
    assert len(rows)==len(methods)*150
    assert {r["question_id"] for r in rows}=={f"q{i:03d}" for i in range(1,151)}
    assert len({(r["question_id"],r["method"]) for r in rows})==len(rows)

    table = {split:{m["method"]:m for m in metrics if m["split"]==split and m["subset"]=="answerable"}
             for split in ("dev","test","all")}
    accuracy_keys=("hit@5","recall@5","recall@10","mrr@10","ndcg@5","all_core@5")
    comparisons=[]
    for name in methods:
        record={"method":name,"label":NAMES[name]}
        for split in ("dev","test","all"):
            for key in (*accuracy_keys,"p50_ms","p95_ms"):
                record[f"{split}_{key}"]=table[split][name][key]
        comparisons.append(record)
    write_csv(RESULTS/"comparison.csv", comparisons)

    topics=defaultdict(list)
    by_query=defaultdict(dict)
    for r in rows:
        if r["split"]=="test" and r["answer_status"]=="answerable":
            topics[r["topic"],r["method"]].append(r)
            by_query[r["question_id"]][r["method"]]=r
    breakdown=[]
    for (topic,method), samples in sorted(topics.items()):
        breakdown.append({"topic":topic,"method":method,"n":len(samples),
                          **{k:round(float(np.mean([x[k] for x in samples])),4) for k in accuracy_keys}})
    write_csv(RESULTS/"test_topic_metrics.csv",breakdown)

    intervals=[]
    rng=np.random.default_rng(42)
    idx=rng.integers(0,len(by_query),(5000,len(by_query)))
    for method in methods:
        d=np.array([v[method]["recall@5"]-v[BASE]["recall@5"] for v in by_query.values()])
        lo,hi=np.percentile(d[idx].mean(axis=1),[2.5,97.5])
        intervals.append({"method":method,"n":len(d),"delta_recall@5":round(float(d.mean()),4),
                          "ci_low":round(float(lo),4),"ci_high":round(float(hi),4)})
    write_csv(RESULTS/"paired_bootstrap.csv",intervals)

    best=max(methods,key=lambda name:float(table["test"][name]["recall@5"]))
    failures=[]
    for qid, vals in by_query.items():
        base=vals[BASE]; improved=vals[best]
        failures.append({"question_id":qid,"question":base["question"],"core_ids":"; ".join(base["core_ids"]),
                         "baseline_top5":"; ".join(base["top10"][:5]),"best_method":best,
                         "best_top5":"; ".join(improved["top10"][:5]),"baseline_recall@5":base["recall@5"],
                         "best_recall@5":improved["recall@5"],"delta":improved["recall@5"]-base["recall@5"],
                         "all_methods_miss@5":all(r["hit@5"]==0 for r in vals.values())})
    failures.sort(key=lambda r:r["delta"],reverse=True)
    write_csv(RESULTS/"test_errors.csv",failures)
    print("Best Recall@5:",best,table["test"][best])
    print("Improved:",failures[:3])
    print("Worst:",failures[-3:])
    print("All methods miss:",[r for r in failures if r["all_methods_miss@5"]][:4])


if __name__=="__main__":
    main()
