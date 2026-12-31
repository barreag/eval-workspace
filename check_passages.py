"""Check every cached passage without allowing tokenizer truncation."""
from collections import defaultdict
import json
from pathlib import Path
from tokenizers import Tokenizer


def audit():
    tokenizer = Tokenizer.from_file("../retrieval-lab/data/tokenizer.json")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    docs = {r["doc"] for r in map(json.loads, Path("data/dev.jsonl").read_text().splitlines())}
    total = longest = over = 0
    for doc in sorted(docs):
        cache = json.loads(Path("data/passages", doc+".json").read_text())
        pages = json.loads(Path("data", doc+".json").read_text())["pages"]
        pieces = defaultdict(list)
        for page, part in zip(cache["parents"], cache["parts"], strict=True):
            pieces[page].append(part)
            length = len(tokenizer.encode(part).ids)
            assert 0 <= page < len(pages) and length <= 256
            longest = max(length, longest)
            total += 1
        for i, text in enumerate(pages):
            if text.strip():
                assert "".join(pieces[i]) == text
                over += len(tokenizer.encode(text).ids) > 256
    print(f"{len(docs)} filings, {total} passages, longest {longest} tokens, {over} pages over 256 tokens")


if __name__ == "__main__":
    audit()
