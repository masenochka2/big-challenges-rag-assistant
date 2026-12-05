import json
import re
from statistics import mean
from collections import defaultdict

from prepare import HERE, prepare, read_rows, digest

RESULTS = HERE / "results"
MODELS = json.loads((HERE / "models.hf.json").read_text())
META = re.compile(
    r"\b(?:баз[аеуыой]?\s+знаний|(?:материалам|срез[аеуыом]?|среза)\s+баз[аеуыой]?|"
    r"в\s+базе\s+не\s+(?:зафиксирован|подтвержден)\w*|предоставленн\w*\s+"
    r"(?:контекст\w*|информаци\w*)|(?:найденн\w*|доступн\w*)\s+контекст\w*|"
    r"из\s+контекст\w*|историческ\w*\s+срез\w*|настройк\w*\s+координатор\w*)\b",
    re.I,
)
HEADINGS = re.compile(r"прямой ответ\s*:|уточнение\s*:|важное замечание\s*:", re.I)


def urls(text):
    return {
        u.rstrip(".,;:!?»\"'*_】。、；!?").rstrip("/")
        for u in re.findall(r"https?://[^\s<>\[\](){},【】]+", text)
    }


def percentile(values, q):
    values = sorted(values)
    i = (len(values) - 1) * q
    lo = int(i)
    return round(values[lo] + (i - lo) * (values[min(lo + 1, len(values) - 1)] - values[lo]), 3)


def load_evaluated(version):
    cases = {c["case_id"]: c for c in prepare(version)}
    reviews = {r["request_id"]: r for r in read_rows(RESULTS / f"review_{version}.jsonl")}
    answers = [
        r for path in sorted(RESULTS.glob(f"answers_{version}_*.jsonl"))
        for r in read_rows(path)
    ]
    expected_models = set(MODELS) if version == "p0" else {"deepseek_flash"}
    expected_pairs = {(case_id, model) for case_id in cases for model in expected_models}
    assert {(r["case_id"], r["model"]) for r in answers} == expected_pairs
    assert len(answers) == len(reviews) == len(expected_pairs)
    assert {r["request_id"] for r in answers} == set(reviews)

    rows = []
    for answer in answers:
        case = cases[answer["case_id"]]
        review = reviews[answer["request_id"]]
        spec = MODELS[answer["model"]]
        assert answer["prompt_sha256"] == case["prompt_sha256"]
        assert answer["request_parameters"] == spec["parameters"]
        assert answer["model_requested"] == spec["model"]
        assert answer["api_provider"] == "DeepInfra"
        assert answer["request_id"] == digest({
            "case_id": case["case_id"], "prompt_sha256": case["prompt_sha256"],
            "alias": answer["model"], "spec": spec,
        })
        facets = review["facet_scores"]
        assert len(facets) == len(case["facets"])
        assert all(x in (0, 1, 2) for x in facets + [
            review["correctness"], review["action"], review["communication"]
        ])
        links = urls(answer["answer"])
        allowed = set().union(*(
            urls(c["text"]) | {c["source_url"].rstrip("/")} for c in case["cards"]
        ))
        rows.append({
            **answer, **review, "core_coverage": case["core_coverage"],
            "facet_coverage": mean(facets) / 2,
            "strict_pass": answer["status"] == "ok" and min(facets) == 2
            and review["correctness"] == review["action"] == 2 and not review["risk"],
            "links": len(links), "links_in_context": len(links & allowed),
        })
    return rows


def metrics(rows):
    complete = [r for r in rows if r["status"] == "ok"]
    return {
        "n": len(rows),
        "complete": len(complete),
        "facet_macro": round(mean(r["facet_coverage"] for r in rows) * 100, 1),
        "facet_micro": round(100 * sum(sum(r["facet_scores"]) for r in rows)
                            / sum(2 * len(r["facet_scores"]) for r in rows), 1),
        **{k: round(mean(r[k] for r in rows) * 50, 1)
           for k in ("correctness", "action", "communication")},
        "risk_n": sum(bool(r["risk"]) for r in rows),
        "strict_n": sum(r["strict_pass"] for r in rows),
        "links": sum(r["links"] for r in rows),
        "links_in_context": sum(r["links_in_context"] for r in rows),
        "no_links": sum(r["links"] == 0 for r in rows),
        "p50_s": percentile([r["latency_ms"] / 1000 for r in complete], .5),
        "p95_s": percentile([r["latency_ms"] / 1000 for r in complete], .95),
        "ttft_p50_s": percentile([r["ttft_ms"] / 1000 for r in complete], .5),
        "cost_total_usd": round(sum(r["reported_cost_usd"] for r in rows), 10),
        "cost_per_1000_complete_usd": round(1000 * mean(r["reported_cost_usd"] for r in complete), 4),
        "input_tokens_mean": round(mean(r["input_tokens"] for r in complete), 3),
        "output_tokens_mean": round(mean(r["output_tokens"] for r in complete), 3),
    }


def coverage_group(row):
    coverage = row["core_coverage"]
    return "unknown" if coverage is None else "zero" if coverage == 0 else "full" if coverage == 1 else "partial"


def compare_models(p0):
    groups = defaultdict(list)
    by_model = {}
    for model in MODELS:
        by_model[model] = {
            mode: metrics([r for r in p0 if r["model"] == model
                           and (mode == "all" or r["context_mode"] == mode)])
            for mode in ("real", "oracle", "all")
        }
    for row in p0:
        if row["context_mode"] == "real":
            groups[coverage_group(row)].append(row)
    by_coverage = {}
    for group, rows in groups.items():
        questions = {r["question_id"] for r in rows}
        oracle = [r for r in p0 if r["context_mode"] == "oracle" and r["question_id"] in questions]
        by_coverage[group] = {
            "questions": len(questions), "real_facet_macro": metrics(rows)["facet_macro"],
            "oracle_facet_macro": metrics(oracle)["facet_macro"],
        }
    return {
        "total": metrics(p0), "models": by_model,
        "real": metrics([r for r in p0 if r["context_mode"] == "real"]),
        "oracle": metrics([r for r in p0 if r["context_mode"] == "oracle"]),
        "by_real_core_coverage": by_coverage,
    }


def compare_prompts(p0, p1):
    ids = {r["case_id"] for r in p1}
    baseline = [r for r in p0 if r["model"] == "deepseek_flash" and r["case_id"] in ids]
    assert len(baseline) == len(p1) == 10
    comparison = {}
    for version, rows in (("p0", baseline), ("p1", p1)):
        comparison[version] = {
            **metrics(rows),
            "internal_context_mentions": sum(bool(META.search(r["answer"])) for r in rows),
            "template_headings": sum(bool(HEADINGS.search(r["answer"])) for r in rows),
        }
    return {"model": "deepseek_flash", "question_ids": sorted(r["question_id"] for r in p1), **comparison}


def main():
    p0, p1 = load_evaluated("p0"), load_evaluated("p1")
    for filename, result in [
        ("model_comparison.json", compare_models(p0)),
        ("prompt_comparison.json", compare_prompts(p0, p1)),
    ]:
        (RESULTS / filename).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(filename)


if __name__ == "__main__":
    main()
