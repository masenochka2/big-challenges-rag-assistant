import json
from pathlib import Path
import numpy as np

P=Path(__file__).parent/"results"
rows=[]
for file in sorted(P.glob("*.json")):
    if file.name == "comparison_summary.json": continue
    d=json.loads(file.read_text())
    for method in set(r["method"] for r in d["results"]):
        a=next(r for r in d["results"] if r["method"]==method and r["split"]=="all" and r["subset"]=="answerable")
        test=next(r for r in d["results"] if r["method"]==method and r["split"]=="test" and r["subset"]=="answerable")
        rows.append({"model":d["model"],"precision":d["precision"],"method":method,
                     "model_mb":d["model_weights_bytes"]/1e6,"rss_mib":d["peak_process_rss_mib"],
                     "index_s":d["index_s"],"load_s":d["model_load_s"],"p50_ms":a["all_question_latency_ms"]["p50"],
                     "p95_ms":a["all_question_latency_ms"]["p95"],"recall5_all":a["recall@5"],"ndcg5_all":a["ndcg@5"],
                     "recall5_test":test["recall@5"],"ndcg5_test":test["ndcg@5"],"all_core5_test":test["all_core@5"],
                     "hit5_test":test["hit@5"]})
print("TABLE")
for r in rows:
    print(" | ".join(f"{k}:{v:.4f}" if isinstance(v,float) else f"{k}:{v}" for k,v in r.items()))

rng=np.random.default_rng(42)
paired=[]
for model in ["minilm","e5_large"]:
    if not (P/f"{model}_fp32.jsonl").exists():continue
    a=[json.loads(l) for l in (P/f"{model}_fp32.jsonl").read_text().splitlines()]
    b=[json.loads(l) for l in (P/f"{model}_int8.jsonl").read_text().splitlines()]
    for method in ["dense","hybrid"]:
        for split in ["all","test"]:
            sel=lambda rows:[r for r in rows if r["method"]==method and r["answer_status"]=="answerable" and (split=="all" or r["split"]==split)]
            x,y=sel(a),sel(b)
            assert [r["question_id"] for r in x]==[r["question_id"] for r in y]
            d=np.array([j["recall@5"]-i["recall@5"] for i,j in zip(x,y)])
            boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
            rec={"model":model,"method":method,"split":split,"delta_recall_pp":float(d.mean()*100),
            "bootstrap95_pp":list(np.percentile(100*boot,[2.5,97.5])),
            "query_recall_worse":int((d<0).sum()),"query_recall_better":int((d>0).sum()),"query_recall_unchanged":int((d==0).sum()),
            "top1_same":float(np.mean([i["ranked_ids"][0]==j["ranked_ids"][0] for i,j in zip(x,y)])),
            "mean_jaccard_top5":float(np.mean([len(set(i["ranked_ids"][:5])&set(j["ranked_ids"][:5]))/len(set(i["ranked_ids"][:5])|set(j["ranked_ids"][:5])) for i,j in zip(x,y)]))}
            paired.append(rec)
            print("PAIR",rec)
for model in ["minilm","e5_large"]:
    if not (P/f"{model}_fp32_vectors.npz").exists():continue
    a=np.load(P/f"{model}_fp32_vectors.npz")
    b=np.load(P/f"{model}_int8_vectors.npz")
    for k in ["queries","corpus"]:
        cos=np.sum(a[k]*b[k],axis=1)
        print("COS",model,k, "mean",float(cos.mean()), "min",float(cos.min()))
(P/"comparison_summary.json").write_text(json.dumps({"table":rows,"paired":paired},ensure_ascii=False,indent=2))
