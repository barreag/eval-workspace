"""Prepare the frozen full-filing DSPy holdout without opening its labels to inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from answer_cases import FINBENCH_TICKERS, read_lines
from answer_v2 import TOKENIZER, TOKENIZER_SHA, packet_digest
from case_study_eval import expected, matched, score
import excerpts as default_packer
from financial_citations import NUMBER, metric_name, normalize_text, number_value, table_cells
from retrieval import pages as pdf_pages
from router import search_slot_reserved
from structured import FieldBM25

MANIFEST = Path("dspy_financial_holdout.json")
SOURCE_DIR = Path("data/dspy_holdout")
BUDGET = 768
OUTPUT_UNITS = {"usd_thousands", "usd_millions", "usd_billions", "percent"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prior_issuers():
    issuers = FINBENCH_TICKERS | {"HST", "SLG"}
    issuers |= {r["id"].split("/", 1)[0] for r in json.loads(Path("data/finqa.json").read_text())}
    archives = ("answer_v2_fresh_groq", "case_study_heldout_groq", "graph_fallback_local",
                "graph_answer_year_replay", "graph_year_packer_local")
    for archive in archives:
        issuers |= {row["group_id"] for row in read_lines(f"results/{archive}.jsonl")}
    return issuers


def manifest():
    spec = json.loads(MANIFEST.read_text())
    if set(spec["sources"]) & prior_issuers():
        raise ValueError("New holdout issuers overlap a previously evaluated cohort")
    counts = Counter(case["group_id"] for case in spec["cases"])
    if set(counts) != set(spec["sources"]) or set(counts.values()) != {3}:
        raise ValueError("Expected three questions per frozen issuer")
    ids = {case["case_id"] for case in spec["cases"]}
    if len(ids) != len(spec["cases"]):
        raise ValueError("Duplicate holdout case ID")
    for case in spec["cases"]:
        request = case["contract"]
        if request["output_unit"] not in OUTPUT_UNITS:
            raise ValueError(f"Unexpected output unit in {case['case_id']}")
        fields = [{k: recorded[k] for k in ("metric", "year")} for recorded in case["source_operands"]]
        if fields != request["operands"]:
            raise ValueError(f"Request differs from source annotations in {case['case_id']}")
    return spec


def verify_sources(spec):
    filings = {}
    for issuer, source in spec["sources"].items():
        pdf = SOURCE_DIR / f"{issuer}.pdf"
        if digest(pdf) != source["sha256"]:
            raise ValueError(f"Unexpected PDF revision for {issuer}")
        filings[issuer] = pdf_pages(pdf)
    for case in spec["cases"]:
        units = filings[case["group_id"]]
        excerpts = [{"page": int(page), "text": units[int(page)]} for page in case["anchors"]]
        if matched(case, excerpts) != expected(case):
            raise ValueError(f"Missing source anchor in {case['case_id']}")
        source = " ".join(excerpt["text"] for excerpt in excerpts)
        observed = {number_value(m[0]) for m in NUMBER.finditer(source)}
        for item in case["source_operands"]:
            v = item["value"] + ("%" if item["unit"] == "percent" else "")
            if number_value(v) not in observed:
                raise ValueError(f"Signed source value missing in {case['case_id']}: {v}")
    return filings


def source_cells_present(case, excerpts):
    """Match signed labeled cells on the frozen source pages, independently of model operands."""
    currency = case["contract"]["report_currency"]
    observed = set()
    for excerpt in excerpts:
        if str(excerpt["page"]) not in case["anchors"]:
            continue
        lines = [clean for line in excerpt["text"].splitlines() if (clean := normalize_text(line))]
        observed.update((cell.metric, cell.year, cell.unit, cell.value)
                        for cell in table_cells(lines, currency))
    return all((metric_name(cell["metric"]), cell["year"], cell["unit"], number_value(cell["value"])[0])
               in observed for cell in case["source_operands"])


def financial_holdout_inputs():
    from tokenizers import Tokenizer

    spec = manifest()
    filings = verify_sources(spec)
    indexes = {ticker: FieldBM25(units) for ticker, units in filings.items()}
    if digest(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer version")
    tok = Tokenizer.from_file(str(TOKENIZER))

    def count(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    for case in spec["cases"]:
        ticker = case["group_id"]
        units = filings[ticker]
        ranking = [page for page, _ in search_slot_reserved(indexes[ticker], case["question"], k=5)]
        contract = {**case["contract"], "report_currency": spec["sources"][ticker]["report_currency"]}
        yield {**case, "contract": contract, "citation_scored": True}, units, ranking, count


def prepare_packet(case, units, ranking, count, packer):
    choices = packer.excerpt_candidates(case["question"], units, ranking)
    excerpts, context, tokens = packer.pack_excerpts(choices, ranking, ranking, count, BUDGET)
    return dict(excerpts=excerpts, context=context, evidence_tokens=tokens,
                context_sha256=packet_digest(context),
                packed_anchor_complete=matched(case, excerpts) == expected(case),
                packed_complete=source_cells_present(case, excerpts))


def financial_holdout_cases():
    for case, units, ranking, count in financial_holdout_inputs():
        yield {**case, "5": prepare_packet(case, units, ranking, count, default_packer)}, None


def grade_holdout(case, excerpts, answer):
    grade = score(case, excerpts, json.dumps(answer))
    value = answer.get("a", "")
    unit_valid = (
        isinstance(value, str)
        and value.strip().endswith("%") == (case["contract"]["output_unit"] == "percent")
    )
    if grade["numeric_correct"] and not unit_valid:
        grade.update(numeric_correct=False, outcome=0)
    if grade["supported"]:
        cited = [ex for ex in excerpts if ex["id"] in answer["c"]]
        if not source_cells_present(case, cited):
            grade.update(supported=False, outcome=0)
    return grade


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    spec = manifest()
    verify_sources(spec)
    print(f'Frozen source checks passed for {len(spec["cases"])} questions across {len(spec["sources"])} issuers.')
    print(f"Manifest SHA-256 {digest(MANIFEST)}")


if __name__ == "__main__":
    main()
