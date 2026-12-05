import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = {
    "keyword_overlap": "Keyword overlap", "bm25": "BM25", "char_tfidf": "Char TF-IDF",
    "minilm": "MiniLM", "baseline_minilm_keyword": "Baseline: MiniLM + keywords",
    "e5": "E5-small", "e5_bm25_rrf": "E5-small + BM25 (RRF)",
    "e5_char_tfidf": "E5-small + char TF-IDF", "hybrid_reranker": "E5-small hybrid + reranker",
    "minilm_char_tfidf": "MiniLM + char TF-IDF", "e5_base": "E5-base",
    "e5_large": "E5-large", "e5_large_char_tfidf": "E5-large + char TF-IDF",
    "e5_large_bm25_rrf": "E5-large + BM25 (RRF)", "ensemble_rrf": "MiniLM + E5-large + TF-IDF (RRF)",
    "e5_large_reranker": "E5-large hybrid + reranker",
}
BASE, BEST = "baseline_minilm_keyword", "e5_large_char_tfidf"
NAVY, TEAL, GRAY = "#18364b", "#168674", "#b1bfcb"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE/"results/full_v2/comparison.csv")
    parser.add_argument("--output", type=Path, default=HERE/"assets")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.results.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    by_method = {r["method"]:r for r in rows}
    rows.sort(key=lambda r:float(r["test_recall@5"]), reverse=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10.5, "axes.labelcolor":NAVY,
                         "axes.titlesize":16, "axes.titleweight":"bold", "text.color":NAVY,
                         "xtick.color":NAVY,"ytick.color":NAVY})
    fig,ax = plt.subplots(figsize=(11,9))
    y=np.arange(len(rows))
    dev=[100*float(r["dev_recall@5"]) for r in rows]
    test=[100*float(r["test_recall@5"]) for r in rows]
    ax.barh(y-.19,dev,height=.34,color=GRAY,label="Dev · n=40")
    colors=[TEAL if r["method"]==BEST else NAVY if r["method"]==BASE else "#6999ae" for r in rows]
    ax.barh(y+.19,test,height=.34,color=colors,label="Test · n=72")
    for j,value in enumerate(test):
        ax.text(value+.65,j+.19,f"{value:.1f}%",va="center",fontsize=9)
    ax.set_yticks(y,[LABELS[r["method"]] for r in rows])
    ax.invert_yaxis(); ax.set_xlim(0,66); ax.set_xlabel("Recall@5, core cards (%)")
    ax.set_title("Retrieval comparison: 16 configurations",loc="left",pad=16)
    ax.grid(axis="x",alpha=.16); ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.legend(handles=[Patch(color=GRAY,label="Dev · n=40"),Patch(color="#6999ae",label="Test · n=72"),Patch(color=TEAL,label="Best test result"),Patch(color=NAVY,label="Original baseline")],loc="lower right",frameon=False)
    fig.text(.10,.015,"Fixed corpus: 93 cards · 150 queries · 112 answerable; provisional relevance labels",fontsize=9,color="#566978")
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(args.output/"recall_comparison.png",dpi=160,bbox_inches="tight")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.5,5.6))
    for r in rows:
        name=r["method"]; x=float(r["test_p50_ms"]); y=100*float(r["test_recall@5"])
        color=TEAL if name==BEST else NAVY if name==BASE else "#859ba8"
        ax.scatter(x,y,s=100 if name in {BEST,BASE} else 48,color=color,zorder=3,
                   edgecolors="white",linewidth=.7)
    offsets={"bm25":(8,5),"char_tfidf":(8,5),"minilm_char_tfidf":(-8,10),
             BASE:(8,-17),"e5_base":(5,-16),"e5_large":(9,-17),
             BEST:(4,11),"e5_large_reranker":(-12,-19),"hybrid_reranker":(-8,-33)}
    for name,(dx,dy) in offsets.items():
        r=by_method[name]
        ax.annotate(LABELS[name],(float(r["test_p50_ms"]),100*float(r["test_recall@5"])),
                    xytext=(dx,dy),textcoords="offset points",ha="right" if dx<0 else "left",
                    fontsize=9,fontweight="bold" if name in {BEST,BASE} else "normal",
                    color=TEAL if name==BEST else NAVY)
    ax.set_xscale("log"); ax.set_xlim(.12,850); ax.set_ylim(15,64)
    ax.set_xlabel("Median CPU retrieval latency (ms, log scale)");ax.set_ylabel("Test Recall@5 (%)")
    ax.set_title("Quality vs. latency",loc="left",pad=13)
    ax.grid(alpha=.18);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.10,.015,"Encoding + retrieval only; model load and LLM generation excluded",fontsize=9,color="#566978")
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(args.output/"quality_latency.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
