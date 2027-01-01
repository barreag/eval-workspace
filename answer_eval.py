"""Paired answer eval using shared router decisions and one local generator."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from urllib.request import Request, urlopen

from answer_cases import NUM, dev_cases, fresh_cases, order
from queries import decompose_query
from retrieval import tokenize
from router import route_query
from structured import FieldBM25

PORT = 18129
BUDGET = 768
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["a", "c"],
    "properties": {"a": {"type": "string"}, "c": {"type": "array", "items": {"type": "integer"}, "maxItems": 5}},
}


def call(path, data, *, timeout=240):
    request = Request(f"http://127.0.0.1:{PORT}/{path}", data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def tokens(text):
    return len(call("tokenize", {"content": text, "add_special": False})["tokens"])


def number(text):
    raw = text.strip().replace("−", "-").replace(",", "").replace("$", "").strip()
    raw = raw.removesuffix("%").strip()
    if raw.startswith("(") and raw.endswith(")"):
        raw = "-" + raw[1:-1].strip()
    if not NUM.fullmatch(raw):
        return None
    try:
        return Decimal(raw.replace(" ", ""))
    except InvalidOperation:
        return None


def numeric_correct(answer, reference):
    a, b = number(answer), number(reference)
    if a is None or b is None:
        return False
    quantum = Decimal(10) ** b.as_tuple().exponent
    return abs(a - b) <= quantum / 2


def anchor_text(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.casefold())
    text = re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", text)
    return " ".join(re.findall(r"[a-z]+|\d+(?:\.\d+)?", text))


def anchor_match(anchor, text):
    if "text" in anchor:
        needle = anchor_text(anchor["text"])
        return bool(needle) and f" {needle} " in f" {text} "
    label = anchor_text(anchor["label"])
    if not label:
        return False
    # Keep the row's original two or more numerical cells where available.
    values = {anchor_text(v) for v in anchor["values"] if number(v) is not None}
    values.discard("")
    for occurrence in re.finditer(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text):
        following = text[occurrence.end():occurrence.end()+155]
        found = sum(f" {value} " in f" {following.strip()} " for value in values)
        if values and found >= min(2, len(values)):
            return True
    return False


def coverage(case, excerpts):
    if "gold_pages" in case:
        return set(case["gold_pages"]) & {x["page"] for x in excerpts}
    normalized = [anchor_text(x["text"]) for x in excerpts]
    return {i for i, anchor in enumerate(case["anchors"])
            if any(anchor_match(anchor, text) for text in normalized)}


def expected(case):
    return set(case["gold_pages"]) if "gold_pages" in case else set(range(len(case["anchors"])))


def selected_windows(question, units, pages):
    # Two local windows per page. Score both arms with the same term weights.
    clean, enriched, _ = decompose_query(question)
    query = Counter(set(tokenize(enriched)))
    query.update(set(tokenize(clean)))
    windows = []
    for rank, page in enumerate(pages):
        text = units[page]
        words = list(re.finditer(r"\S+", text))
        candidates = []
        for start in range(0, len(words), 48):
            end = min(start + 64, len(words))
            chunk = text[words[start].start():words[end-1].end()]
            present = set(tokenize(chunk))
            score = sum(query[w] for w in present & query.keys())
            candidates.append((score, start, chunk))
            if end == len(words):
                break
        seen = []
        for score, start, chunk in sorted(candidates, key=lambda x: (-x[0], x[1])):
            if all(abs(start - other) >= 64 for other in seen):
                seen.append(start)
                windows.append((score + 4/(1+rank) - 2*(len(seen)-1), page, start, chunk))
            if len(seen) == 2:
                break
    windows.sort(key=lambda x: (-x[0], pages.index(x[1]), x[2]))
    return [dict(id=i+1, page=page, text=text) for i, (_, page, _, text) in enumerate(windows)]


def render(excerpts):
    return "\n\n".join(f"[{item['id']}] {item['text']}" for item in excerpts)


def pack(windows, allowed, token_count=tokens):
    chosen = []
    for item in windows:
        if item["page"] in allowed and token_count(render(chosen + [item])) <= BUDGET:
            chosen.append(item)
    context = render(chosen)
    return chosen, context, token_count(context)


def generate(question, context):
    prompt = (
        "<|im_start|>system\n"
        "Answer the financial question using only the numbered filing excerpts. "
        "Compute when needed. Return JSON with a as only the answer number in the requested "
        "units (use % for percentages), and c as an array of the excerpt IDs supporting it. "
        'If the excerpts lack the needed evidence, output {"a":"MISSING_EVIDENCE","c":[]}.'
        "<|im_end|>\n<|im_start|>user\n"
        f"Question: {question}\n\nExcerpts:\n{context}<|im_end|>\n<|im_start|>assistant\n"
    )
    start = perf_counter()
    response = call("completion", {"prompt": prompt, "json_schema": SCHEMA, "temperature": 0,
                                   "n_predict": 36, "cache_prompt": False, "seed": 42})
    elapsed = 1000 * (perf_counter() - start)
    raw = response["content"]
    try:
        answer = json.loads(raw)
    except ValueError:
        answer = {}
    return answer, raw, elapsed, response.get("timings", {})


def evaluate(case, pages, windows, completions):
    start = perf_counter()
    excerpts, context, token_count = pack(windows, set(pages))
    pack_ms = 1000 * (perf_counter() - start)
    reused = context in completions
    if not reused:
        completions[context] = generate(case["question"], context)
    answer, raw, gen_ms, timings = completions[context]
    scores = score_response(case, excerpts, answer)
    return dict(candidate_units=pages, excerpt_ids={x["id"]: x["page"] for x in excerpts},
                evidence_tokens=token_count, raw=raw, **scores,
                candidate_gold=sorted(coverage(case, [{"page": p, "text": case["units"][p]} for p in pages])),
                packed_gold=sorted(coverage(case, excerpts)), pack_ms=pack_ms,
                generation_ms=gen_ms, reused_identical_prompt=reused, timings=timings)


def score_response(case, excerpts, answer):
    """Use the same answer and citation checks across packers and checkpoints."""
    s = answer.get("a", "").strip()
    cites = answer.get("c", [])
    by_id = {x["id"]: x for x in excerpts}
    valid_cites = bool(cites) and len(cites) == len(set(cites)) and set(cites) <= by_id.keys()
    source = [by_id[i] for i in cites if i in by_id]
    target = expected(case)
    cited = coverage(case, source)
    # Also reject extra citations with no annotated support.
    grounded = valid_cites and cited == target and all(coverage(case, [x]) for x in source)
    correct = numeric_correct(s, case["answer"])
    return dict(answer=s, citations=cites, abstained=s == "MISSING_EVIDENCE",
                invalid=not answer, numeric_correct=correct, valid_cites=valid_cites,
                cited_gold=sorted(cited), supported=grounded, outcome=int(correct and grounded))


def run(name):
    cases = list(fresh_cases() if name == "fresh" else dev_cases())
    output = Path(f"results/answer_{name}.jsonl")
    done = {row["case_id"] for row in map(json.loads, output.read_text().splitlines())} if output.exists() else set()
    controls = {r["case_id"] for r in sorted(cases, key=lambda r: order(r["case_id"]))[:4]} if name == "fresh" else set()
    print(f"{name}: {len(cases)} cases", flush=True)
    for i, case in enumerate(cases):
        cid = case["case_id"]
        if cid in done:
            continue
        index = FieldBM25(case["units"])
        started = perf_counter()
        decision = route_query(index, case["question"], k=15)
        route_ms = (perf_counter() - started) * 1000
        pages = [p for p, _ in decision["ranking"]]
        start = perf_counter()
        windows = selected_windows(case["question"], case["units"], pages)
        window_ms = (perf_counter() - start) * 1000
        record = dict(case_id=cid, group_id=case["group_id"], target=sorted(expected(case)),
                      route=decision["decision"], risk=decision["risk"], route_ms=route_ms, window_ms=window_ms)
        budgets = (5, 15) if i % 2 == 0 else (15, 5)
        completions = {}
        for k in budgets:
            record[str(k)] = evaluate(case, pages[:k], windows, completions)
        if cid in controls:
            record["control"] = evaluate(case, [], [], completions)
        with output.open("a") as stream:
            print(json.dumps(record), file=stream)
        print(f"{i+1}/{len(cases)} {cid}", flush=True)


if __name__ == "__main__":
    name, = sys.argv[1:]
    if name not in ("fresh", "dev"):
        raise SystemExit("Expected fresh or dev")
    run(name)
