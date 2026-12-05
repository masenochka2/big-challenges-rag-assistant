import json
import re
from pathlib import Path


def load_cards(kb: Path):
    cards = []
    ids = set()
    for section in re.split(r"^##\s+", kb.read_text(encoding="utf-8"), flags=re.M)[1:]:
        title, _, rest = section.partition("\n")
        boundaries = list(re.finditer(r"^\s*<!--\s*(\{.*?\})\s*-->", rest, flags=re.M | re.S))
        if not boundaries or rest[:boundaries[0].start()].strip():
            raise ValueError(f"No metadata: {title}")
        for i, match in enumerate(boundaries):
            meta = json.loads(match.group(1))
            end = boundaries[i+1].start() if i+1 < len(boundaries) else len(rest)
            text = rest[match.end():end].strip()
            if meta["id"] in ids or not text:
                raise ValueError(f"Bad card: {meta['id']}")
            ids.add(meta["id"])
            cards.append(dict(meta, title=title.strip(), text=text))
    return cards


def clean(text):
    # The complete cards (including original sources) remain available for citations.
    text = re.sub(r"(?m)^(?:Источник|Источники|Дополнительно):.*$", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    return text.strip()


def index_text(card):
    return f"{card['title']}\n{clean(card['text'])}"
