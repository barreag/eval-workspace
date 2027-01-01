"""Parse signed source values and validate requests against explicit financial table cells."""
from dataclasses import dataclass
from decimal import Decimal
import re

MAGNITUDE = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
CURRENCY = r"[$€£]"
ACCOUNTING = rf"(?:{CURRENCY}\s*)?\(\s*(?:{CURRENCY}\s*)?{MAGNITUDE}\s*%?\s*\)(?:\s*%)?"
PREFIX = rf"(?:[-+−]\s*(?:{CURRENCY}\s*)?|{CURRENCY}\s*(?:[-+−]\s*)?)?"
NUMBER = re.compile(rf"(?<![\w.,+−-])(?:{ACCOUNTING}|{PREFIX}{MAGNITUDE}(?:\s*%)?)(?![\w%]|[.,]\d)")
CELL = re.compile(rf"{NUMBER.pattern}|(?<![^\s|])[—–-](?![^\s|])")
PERIOD_COLUMNS = re.compile(r"(?:\|\s*(?:fy\s*)?(?:19|20)\d{2}\s*)+\|?$")
ANNUAL = re.compile(r"\byears?\b|\bfy\b|\bdecember 31\b")
INTERIM = re.compile(r"\bquarter(?:ly)?\b|\b(?:three|six|nine|3|6|9) months\b")
SCALE = re.compile(r"\bin (thousands|millions|billions)\b")
PERCENT_TABLE = re.compile(r"\b(?:as a percentage|percent(?:age)? of)\b")
OTHER_CURRENCY = re.compile(r"\b(?:cad|aud|nzd|eur|gbp|hkd|sgd|yen|euros?)\b|"
                            r"\b(?:canadian|australian|hong kong|singapore) dollars\b")
FOOTNOTE = re.compile(r"(?:\s*\(\d+\))+$")
SCALES = {"usd": 1, "usd_thousands": 1_000, "usd_millions": 1_000_000,
          "usd_billions": 1_000_000_000}
OPERAND_COUNTS = {"lookup": 1, "change": 2, "growth": 2, "margin": 2}


def normalize_text(text):
    return " ".join(text.casefold().replace("−", "-").split())


def number_value(text):
    compact = re.sub(r"[\s,$€£]", "", text.replace("−", "-"))
    percent = "%" in compact
    compact = compact.replace("%", "")
    if compact.startswith("("):
        compact = "-" + compact[1:-1]
    return Decimal(compact), percent


def quote_occurrences(source, quote):
    start = source.find(quote)
    while start >= 0:
        yield start, start + len(quote)
        start = source.find(quote, start + 1)


def metric_name(text):
    return " ".join(re.findall(r"[\w]+", FOOTNOTE.sub("", text.strip().casefold())))


@dataclass(frozen=True)
class CitedCell:
    start: int
    stop: int
    metric: str
    year: int
    unit: str | None
    value: Decimal
    percent: bool


def table_cells(lines, report_currency):
    """Read rows with explicit annual year columns, keeping offsets in the joined excerpt."""
    years = ()
    unit = None
    offset = 0
    for line in lines:
        start = offset
        offset += len(line) + 1
        columns = PERIOD_COLUMNS.search(line)
        if columns and ANNUAL.search(line) and not INTERIM.search(line):
            years = tuple(int(y) for y in re.findall(r"\d{4}", columns[0]))
            sizes = set(SCALE.findall(line.split("except", 1)[0]))
            unit = (f"usd_{next(iter(sizes))}"
                    if report_currency == "USD" and len(sizes) == 1
                    and not OTHER_CURRENCY.search(line) and not PERCENT_TABLE.search(line)
                    else None)
            continue
        if columns:
            years, unit = (), None
            continue
        leading_pipe = int(line.startswith("|"))
        label, sep, cells = line[leading_pipe:].partition("|")
        if not years or not sep or not re.search(r"[a-z]", label):
            continue
        matches = list(CELL.finditer(cells))
        if len(matches) != len(years) or re.sub(r"[\s|]", "", CELL.sub("", cells)):
            continue
        boundary = start + leading_pipe + len(label) + 1
        for year, match in zip(years, matches, strict=True):
            token = match[0]
            if token in {"—", "–", "-"}:
                continue
            value, percent = number_value(token)
            source_unit = "percent" if percent else unit
            if "per share" in label or "shares outstanding" in label or "weighted-average shares" in label:
                source_unit = None
            if any(symbol in token for symbol in "€£"):
                source_unit = None
            yield CitedCell(boundary + match.start(), boundary + match.end(),
                            metric_name(label), year, source_unit, value, percent)


def resolve_operand(lines, spans, value, percentage, expected, report_currency):
    """Resolve all fields to one actual cell within the quoted span."""
    candidates = [c for c in table_cells(lines, report_currency)
                  if c.value == value and c.percent == percentage
                  and any(start <= c.start and c.stop <= stop for start, stop in spans)]
    if not candidates:
        return None, "source_cell_unresolved"
    candidates = [c for c in candidates if c.metric == metric_name(expected["metric"])]
    if not candidates:
        return None, "source_metric_mismatch"
    candidates = [c for c in candidates if c.year == expected["year"]]
    if not candidates:
        return None, "source_period_mismatch"
    units = {c.unit for c in candidates}
    if None in units or len(units) != 1:
        return None, "source_unit_unresolved"
    return candidates[0], None


def expected_result(contract, cells):
    """Apply the requested operation and units to the verified source cells."""
    output_unit, operation = contract["output_unit"], contract["operation"]
    if operation not in OPERAND_COUNTS or len(cells) != OPERAND_COUNTS[operation]:
        raise ValueError("Unsupported operation or operand count")
    units = {c.unit for c in cells}
    if operation == "lookup" and output_unit == "percent" and units == {"percent"}:
        return cells[0].value
    if not units <= SCALES.keys():
        raise ValueError("Incompatible source units")
    values = [c.value * SCALES[c.unit] for c in cells]
    if operation == "lookup" and output_unit in SCALES:
        return values[0] / SCALES[output_unit]
    if operation == "change" and output_unit in SCALES:
        return (values[0] - values[1]) / SCALES[output_unit]
    if output_unit == "percent" and operation == "growth":
        if values[1] <= 0:
            raise ValueError("Growth requires a positive earlier-period base")
        return (values[0] - values[1]) / values[1] * 100
    if output_unit == "percent" and operation == "margin":
        return values[0] / values[1] * 100
    raise ValueError("Incompatible output unit")
