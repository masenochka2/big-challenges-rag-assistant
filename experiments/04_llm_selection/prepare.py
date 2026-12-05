import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read_rows(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def format_context(cards):
    return "\n\n---\n\n".join(
        f"[Фрагмент {i}]\nИсточник: {card['source_url']}\n"
        f"Раздел: {card['title']}\n\n{card['text']}".strip()
        for i, card in enumerate(cards, 1)
    )


def prepare(version="p0"):
    cards = {card["id"]: card for card in read_rows(HERE / "data/cards.jsonl")}
    recipes = read_rows(HERE / "data/cases.jsonl")
    template = (HERE / "prompts/p0.txt").read_text(encoding="utf-8")
    extra = (HERE / "prompts/p1.txt").read_text(encoding="utf-8")
    selected = {c["case_id"]: c for c in read_rows(HERE / "data/p1_cases.jsonl")}
    cases = []
    for recipe in recipes:
        if version == "p1" and recipe["case_id"] not in selected:
            continue
        context = [cards[i] for i in recipe["context_ids"]]
        prompt = template.format(
            context=format_context(context),
            question=recipe["question"],
            as_of_date=recipe["as_of_date"],
        )
        sha = hashlib.sha256(prompt.encode()).hexdigest()
        if sha != recipe["prompt_sha256"]:
            raise ValueError(f"P0 prompt changed: {recipe['case_id']}")
        case = {
            k: v for k, v in recipe.items()
            if k not in ("reference_ids", "prompt_sha256", "note", "facets", "critical_errors")
        }
        case["cards"] = context
        case["reference_cards"] = [cards[i] for i in recipe["reference_ids"]]
        case["core_coverage"] = recipe["core_coverage"]
        case["facets"] = recipe["facets"]
        case["critical_errors"] = recipe["critical_errors"]
        case["note"] = recipe["note"]
        if version == "p1":
            prompt += extra
        case["prompt"] = prompt
        case["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
        if version == "p1":
            expected = selected[case["case_id"]]
            if case["prompt_sha256"] != expected["prompt_sha256"]:
                raise ValueError(f"P1 prompt changed: {case['case_id']}")
            case["p0_prompt_sha256"] = sha
            case["prompt_version"] = expected["prompt_version"]
        order = ["case_id", "question_id", "question", "topic", "split", "as_of_date",
                 "answer_status", "context_mode", "context_ids", "context_chars", "cards",
                 "reference_cards", "core_coverage", "facets", "critical_errors", "note",
                 "prompt", "prompt_sha256", "p0_prompt_sha256", "prompt_version"]
        cases.append({k: case[k] for k in order if k in case})
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["p0", "p1"], default="p0")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or HERE / "runs" / f"cases_{args.version}.jsonl"
    cases = prepare(args.version)
    write_rows(output, cases)
    print(json.dumps({"cases": len(cases), "sha256": file_digest(output)}, indent=2))


if __name__ == "__main__":
    main()
