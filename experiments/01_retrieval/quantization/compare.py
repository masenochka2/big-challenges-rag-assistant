"""One isolated process per model/precision. Run with the Experiment 01 source tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--experiment01", type=Path, required=True)
parser.add_argument("--kb", type=Path, required=True)
parser.add_argument("--dataset", type=Path, required=True)
parser.add_argument("--model-dir", type=Path)
parser.add_argument("--model", choices=["minilm","e5_large","bm25"], required=True)
parser.add_argument("--precision", choices=["fp32","int8","none"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--repeats", type=int, default=2)
args = parser.parse_args()
sys.path.insert(0, str(args.experiment01.resolve()))
from offline_guard import isolate_network
isolate_network()

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from evaluate_full import FullEncoder, MODELS
from evaluate import BM25, clean, rank, evaluate_ranking
from corpus import load_cards
import onnxruntime as ort
ort.disable_telemetry_events()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def stats(values):
    return {"p50":round(float(np.median(values)),3), "p95":round(float(np.percentile(values,95)),3)}

assert sha(args.kb) == "9adebfc8c4a12f37baf08e151a770d348ace12ff0c391028b57ea401b70e1bb7"
assert sha(args.dataset) == "8670c845e96bb193ea9deaebafb4e4273edf1705d1a29bf1983e148a3ff926e6"
cards = load_cards(args.kb)
ids = [c["id"] for c in cards]
texts = [f"{c['title']}\n{clean(c['text'])}" for c in cards]
rows = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines()]
assert len(rows) == 150 and len(cards) == 93
assert all(set(q["relevance"]) <= set(ids) for q in rows)
args.output.mkdir(parents=True,exist_ok=True)
stem = f"{args.model}_{args.precision}"
neural = args.model != "bm25"
assert (neural and args.precision != "none") or (not neural and args.precision == "none")
model_files = {}
tokenizer_bytes = 0
load_s = 0
if neural:
    directory = args.model_dir / args.model
    model_files = {p.name:p.stat().st_size for p in directory.glob("model.onnx*") if not p.name.endswith(".part")}
    tokenizer_bytes = (directory/"tokenizer.json").stat().st_size
    tfidf = TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True)
    t = time.perf_counter()
    sparse = tfidf.fit_transform(texts)
    lexical_index_s = time.perf_counter()-t
    t = time.perf_counter()
    enc = FullEncoder(args.model,args.model_dir,args.threads)
    load_s = time.perf_counter()-t
    t = time.perf_counter()
    matrix = enc.embedding(texts, batch=4 if args.model=="e5_large" else 8)
    index_s=time.perf_counter()-t
    for _ in range(3):
        enc.embedding(["Что такое Большие вызовы?"], is_query=True)
    print(f"{stem}: loaded in {load_s:.2f}s; index {matrix.shape} in {index_s:.2f}s",flush=True)
else:
    t = time.perf_counter()
    bm25 = BM25(texts)
    index_s = time.perf_counter()-t
    lexical_index_s = None
    for _ in range(3): bm25.score("Что такое Большие вызовы?")
results = []
vectors = []
for i,q in enumerate(rows):
    query = q["question"]
    timings = {"dense":[],"hybrid":[]} if neural else {"bm25":[]}
    orders = {}
    for rep in range(args.repeats):
        start = time.perf_counter()
        if neural:
            vec = enc.embedding([query],is_query=True)[0]
            dense = matrix @ vec
            orders["dense"]=rank(dense,ids)
            timings["dense"].append((time.perf_counter()-start)*1000)
            sparse_scores=(sparse @ tfidf.transform([query]).T).toarray().ravel()
            orders["hybrid"]=rank(.75*dense+.25*sparse_scores,ids)
            timings["hybrid"].append((time.perf_counter()-start)*1000)
        else:
            orders["bm25"]=rank(bm25.score(query),ids)
            timings["bm25"].append((time.perf_counter()-start)*1000)
    if neural: vectors.append(vec)
    for method,order in orders.items():
        results.append({"question_id":q["question_id"],"split":q["split"],"answer_status":q["answer_status"],
                        "method":method, "ranked_ids":[ids[j] for j in order[:10]],
                        "latency_ms":timings[method], **evaluate_ranking(order,q,ids)})
    if (i+1)%25==0: print(f"{stem}: {i+1}/{len(rows)}",flush=True)
data = {"model":args.model,"precision":args.precision,"model_revision":MODELS[args.model][1] if neural else None,
        "model_files_bytes":model_files,"model_weights_bytes":sum(model_files.values()),"tokenizer_bytes":tokenizer_bytes,
        "model_load_s":load_s,"index_s":index_s,"lexical_index_s":lexical_index_s,
        "peak_process_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        "vector_index_bytes":matrix.nbytes if neural else None,
        "threads":args.threads,"repeats":args.repeats,"onnxruntime":ort.__version__,"python":platform.python_version(),
        "kb_sha256":sha(args.kb),"dataset_sha256":sha(args.dataset),"cpu":next((l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), "unknown"),
        "results":[]}
for method in sorted({r["method"] for r in results}):
    group = [r for r in results if r["method"] == method]
    perf = stats([x for r in group for x in r["latency_ms"]])
    for split in ["all","dev","test"]:
        for status in ["answerable","partial"]:
            group2=[r for r in group if (split=="all" or r["split"]==split) and r["answer_status"]==status]
            if not group2: continue
            data["results"].append({"method":method,"split":split,"subset":status,"n":len(group2),
                                    **{k:float(np.mean([r[k] for r in group2 if r[k] is not None])) for k in ["recall@5","ndcg@5","hit@5","all_core@5","mrr@10","recall@10"]},
                                    "all_question_latency_ms":perf})
(args.output/(stem+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2))
(args.output/(stem+".jsonl")).write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in results)+"\n")
if neural: np.savez_compressed(args.output/(stem+"_vectors.npz"),queries=np.array(vectors),corpus=matrix)
print(json.dumps({k:v for k,v in data.items() if k!="results"},ensure_ascii=False),flush=True)
print([r for r in data["results"] if r["split"]=="all" and r["subset"]=="answerable"],flush=True)
