"""Audit passage evidence and replay the same candidate pages with corrected inputs."""
import json
import re
from collections import defaultdict
from pathlib import Path

from cross import CrossEncoder
from evaldesign.diagnosis import diagnose
from grade import grade


def locate(text, quote):
    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    return list(re.finditer(pattern, text, re.IGNORECASE)) if pattern else []


def matchable_excerpts(evidence, page):
    """A whole-page citation provides no independent passage boundary."""
    excerpts = []
    for item in evidence:
        quote = (item["evidence_text"] or "").strip()
        full = " ".join((item.get("evidence_text_full_page") or "").split()).casefold()
        normalized = " ".join(quote.split()).casefold()
        if not normalized or not full or normalized == full:
            continue
        if normalized != " ".join(page.split()).casefold():
            excerpts.append(quote)
    return list(dict.fromkeys(excerpts))


def source_parts(cache):
    by_page = defaultdict(dict)
    for i, (page, part) in enumerate(zip(cache["parents"], cache["parts"], strict=True)):
        by_page[page][i] = part
    return by_page


def visible(model, question, text):
    pair = model.tokenizer.encode(question, text)
    return text[:max((end for source, (_, end) in zip(pair.sequence_ids, pair.offsets)
                      if source == 1), default=0)]


def audit_page(question, quotes, parts, selected, model):
    page = "".join(parts.values())
    if not quotes:
        return dict(status="page_only"), None, None
    locations = [locate(page, quote) for quote in quotes]
    if not all(locations):
        return dict(status="alignment_failed", aligned=sum(map(bool, locations)),
                    anchors=len(quotes)), None, None
    matches = [i for i, text in parts.items()
               if all(locate(visible(model, question, text), quote) for quote in quotes)]
    shown = visible(model, question, parts[selected]) if selected is not None else ""
    count = sum(bool(locate(shown, quote)) for quote in quotes)
    if selected is None:
        status = "outside_pool"
    elif count == len(quotes):
        status = "selected"
    elif matches:
        status = "other_passage"
    else:
        status = "no_single_passage"
    # Existing passage substitution is separate from the label-assisted span probe.
    alternative = matches[0] if status == "other_passage" else None
    # Keep adjacent words and values when stitching locally verified evidence lines.
    spans = []
    for hits in locations:
        match = hits[0]
        start = page.rfind("\n", 0, match.start()) + 1
        end = page.find("\n", match.end())
        spans.append(page[start:end if end != -1 else len(page)].strip())
    composed = "\n".join(dict.fromkeys(spans))
    if not all(locate(visible(model, question, composed), quote) for quote in quotes):
        composed = None
    return dict(status=status, anchors=len(quotes), selected_matches=count,
                matching_passages=matches, alternative=alternative), alternative, composed


def run():
    dev = set(json.loads(Path("splits.json").read_text())["dev"])
    rows = list(map(json.loads, Path("results/chunks.jsonl").read_text().splitlines()))
    assert len(rows) == len(dev) and {r["case_id"] for r in rows} == dev
    questions = {q["financebench_id"]: q
                 for q in map(json.loads, Path("data/questions.jsonl").read_text().splitlines())
                 if q["financebench_id"] in dev}
    anchors = json.loads(Path("passage_anchors.json").read_text())
    regression_ids = {r["case_id"] for r in rows if r["cross"]["outcome"] < r["fusion"]["outcome"]}
    assert set(anchors) == regression_ids | {"financebench_id_03029"}
    model = CrossEncoder()
    records = []
    for row in rows:
        cid = row["case_id"]
        question = questions[cid]
        query = question["question"]
        cache = json.loads(Path("data/passages", row["doc"] + ".json").read_text())
        parts = source_parts(cache)
        candidates = {c["page"]: c["passage"] for c in row["candidates"]}
        assert all(i in parts[p] for p, i in candidates.items())
        assert set(row["gold"]) == {e["evidence_page_num"] for e in question["evidence"]
                                   if e["doc_name"] == row["doc"]}
        record = dict(case_id=cid, company=question["company"], gold=row["gold"],
                      previously_regressed=cid in regression_ids, excerpts={}, manual={})
        replacements, stitched = {}, {}
        for page in row["gold"]:
            selected = candidates.get(page)
            evidence = [e for e in question["evidence"] if e["evidence_page_num"] == page]
            quotes = matchable_excerpts(evidence, "".join(parts[page].values()))
            record["excerpts"][page], _, _ = audit_page(query, quotes, parts[page], selected, model)
            if cid in anchors:
                quotes = anchors[cid][str(page)]
                audit, alt, composed = audit_page(query, quotes, parts[page], selected, model)
                record["manual"][page] = audit
                assert audit["status"] != "alignment_failed", (cid, page, quotes)
                if alt is not None:
                    replacements[page] = parts[page][alt]
                if selected is not None and audit["status"] != "selected" and composed:
                    stitched[page] = composed
        if cid in anchors:
            def replay(overrides):
                inputs = [(page, overrides.get(page, parts[page][i]))
                          for page, i in candidates.items()]
                ranked = model.rerank(query, inputs, k=len(inputs))
                top = [p for p, _ in ranked[:5]]
                return dict(pages=top, ranking=ranked,
                            **grade(top, row["gold"], cache["pages"]))

            baseline = replay({})
            assert baseline["pages"] == row["cross"]["pages"], cid
            record["baseline"] = baseline
            record["existing"] = replay(replacements) if replacements else baseline
            stitched.update(replacements)
            record["span_probe"] = replay(stitched) if stitched else baseline
            record["existing_changed_pages"] = sorted(replacements)
            record["span_changed_pages"] = sorted(stitched)
            # Quantized inference can change logits for unchanged pairs across batches.
            # Score each pair independently to control for that effect.
            def individual(page, text):
                return model.rerank(query, [(page, text)], k=1)[0][1]

            original_logits = {p: individual(p, parts[p][i]) for p, i in candidates.items()}
            replacement_logits = {p: individual(p, t) for p, t in stitched.items()}

            def unbatched(overrides):
                logits = original_logits | {p: replacement_logits[p] for p in overrides}
                ranked = sorted(logits.items(), key=lambda pair: -pair[1])
                top = [p for p, _ in ranked[:5]]
                return dict(pages=top, ranking=ranked, **grade(top, row["gold"], cache["pages"]))

            record["independent"] = {label: unbatched(overrides) for label, overrides in
                (("baseline", {}), ("existing", replacements), ("span_probe", stitched))}
            pool_first = sorted(candidates, key=lambda p: p not in row["gold"])[:5]
            ceiling = grade(pool_first, row["gold"], cache["pages"])["outcome"]
            probes = {
                "baseline": lambda _: baseline["outcome"],
                "check_eval": lambda _: dict(eval_faulty=False, reason="Frozen page grader and reproduced ranking"),
                "substitute_correct_output": lambda _: ceiling,
            }
            if replacements:
                probes["correct_inputs"] = lambda _: record["existing"]["outcome"]
            record["diagnosis"] = diagnose(dict(case_id=cid, trace_id=cid,
                end_to_end=baseline["outcome"]), "reranker", probes)
        records.append(record)
    output = Path("results/passage_diagnosis.jsonl")
    temp = output.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r) + "\n" for r in records))
    temp.replace(output)


if __name__ == "__main__":
    run()
