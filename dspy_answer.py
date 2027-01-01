"""Extract cited numbers and calculate a scalar answer from a restricted expression."""
import ast
import json
import operator
import re
from decimal import Decimal, DecimalException, localcontext
from itertools import permutations

from financial_citations import (NUMBER, OPERAND_COUNTS, expected_result, normalize_text, number_value,
                                 quote_occurrences, resolve_operand)

MISSING = {"a": "MISSING_EVIDENCE", "c": []}
INSTRUCTIONS = (
    "Read only the numbered filing excerpts. Match the requested metric, company, fiscal "
    "period, and units. Identify every source value needed before choosing the calculation. "
    "Give each value a short verbatim quote that contains the number and identifies its row "
    "or meaning. Accounting parentheses are negative. Preserve the source sign and any "
    "percent sign. Use x1, x2, and so on in the order of the operands. For a direct signed "
    "lookup use x1. Make any requested magnitude conversion explicit in the expression. "
    "For a calculation return a formula in those variables. Convert units explicitly. "
    "For a calculated percentage multiply the fractional result by 100 in the expression. "
    "A quoted percentage is already on that scale. Set percent to true in both cases. "
    "If an operand is missing or the period cannot be verified, return an empty "
    "expression, no operands, and percent false."
)
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["expression", "operands", "percent"],
    "properties": {
        "expression": {"type": "string"},
        "percent": {"type": "boolean"},
        "operands": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["value", "quote", "excerpt_id"],
                "properties": {
                    "value": {"type": "string"},
                    "quote": {"type": "string"},
                    "excerpt_id": {"type": "integer"},
                },
            },
        },
    },
}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv}
CONSTANTS = {1, 2, 100, 1_000, 1_000_000, 1_000_000_000}


def calculate(expression, variables):
    if len(expression) > 160:
        raise ValueError("Expression is too long")
    used = set()

    def visit(node):
        if isinstance(node, ast.Name) and node.id in variables:
            used.add(node.id)
            return variables[node.id]
        if (isinstance(node, ast.Constant) and type(node.value) is int
                and node.value in CONSTANTS):
            return Decimal(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("Unsupported expression")

    with localcontext() as context:
        context.prec = 24
        result = visit(ast.parse(expression.strip(), mode="eval").body)
    if not used or used != set(variables) or result.adjusted() > 24:
        raise ValueError("Expression must use each cited input and yield a bounded scalar")
    return result


def check_output(raw, excerpts, *, contract=None):
    """Return the existing grader format and the first failed validation, if any."""
    try:
        item = json.loads(raw)
    except (TypeError, ValueError):
        return {}, "invalid_json"
    if not isinstance(item, dict):
        return {}, "invalid_shape"
    expression, operands, percent = (item.get(k) for k in ("expression", "operands", "percent"))
    if not isinstance(expression, str) or not isinstance(operands, list) or type(percent) is not bool:
        return {}, "invalid_shape"
    if not expression.strip() and not operands and not percent:
        return MISSING.copy(), "model_abstained"
    if not 1 <= len(operands) <= 8:
        return MISSING.copy(), "invalid_operands"
    evidence = {p["id"]: [clean for line in p["text"].splitlines() if (clean := normalize_text(line))]
                for p in excerpts}
    if contract and len(operands) != len(contract["operands"]):
        return MISSING.copy(), "contract_operand_count"
    if contract and len(operands) != OPERAND_COUNTS.get(contract["operation"]):
        return MISSING.copy(), "contract_operation_unresolved"
    variables, citations, links = {}, [], []
    for pos, operand in enumerate(operands, 1):
        if not isinstance(operand, dict):
            return {}, "invalid_shape"
        val, quote, excerpt_id = (operand.get(k) for k in ("value", "quote", "excerpt_id"))
        if (not isinstance(val, str) or not NUMBER.fullmatch(val.strip())
                or not isinstance(quote, str) or type(excerpt_id) is not int):
            return MISSING.copy(), "invalid_operand"
        quote = normalize_text(quote)
        lines = evidence.get(excerpt_id, [])
        source = " ".join(lines)
        spans = list(quote_occurrences(source, quote)) if quote else []
        if len(quote) > 300 or not re.search(r"[a-z]{2,}", quote) or not spans:
            return MISSING.copy(), "quote_not_in_excerpt"
        try:
            value, percentage = number_value(val.strip())
        except DecimalException:
            return MISSING.copy(), "invalid_operand"
        cited = {number_value(m.group()) for m in NUMBER.finditer(source)
                 if any(start <= m.start() and m.end() <= end for start, end in spans)}
        if (value, percentage) not in cited:
            if (-value, percentage) in cited:
                return MISSING.copy(), "source_sign_mismatch"
            if (value, not percentage) in cited:
                return MISSING.copy(), "source_unit_mismatch"
            return MISSING.copy(), "number_not_in_quote"
        if contract:
            matches = [resolve_operand(lines, spans, value, percentage, expected,
                                       contract.get("report_currency"))
                       for expected in contract["operands"]]
            linked = {i: cell for i, (cell, reason) in enumerate(matches) if reason is None}
            if not linked:
                return MISSING.copy(), matches[pos-1][1]
            links.append(linked)
        variables[f"x{pos}"] = value
        citations.append(excerpt_id)
    try:
        value = calculate(expression, variables)
    except (SyntaxError, ValueError, DecimalException):
        return MISSING.copy(), "invalid_formula"
    if contract:
        if percent != (contract["output_unit"] == "percent"):
            return MISSING.copy(), "result_unit_mismatch"
        assignments = [
            [links[operand][slot] for slot, operand in enumerate(order)]
            for order in permutations(range(len(links)))
            if all(slot in links[operand] for slot, operand in enumerate(order))
        ]
        if not assignments:
            return MISSING.copy(), "contract_operands_unresolved"
        expected_values = set()
        with localcontext() as context:
            context.prec = 24
            for cells in assignments:
                try:
                    expected_values.add(expected_result(contract, cells))
                except (ValueError, DecimalException):
                    continue
        if len(expected_values) != 1:
            return MISSING.copy(), "contract_calculation_unresolved"
        expected, = expected_values
        if abs(value - expected) > max(Decimal("1e-18"), abs(expected) * Decimal("1e-21")):
            return MISSING.copy(), "result_calculation_mismatch"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return {"a": text + ("%" if percent else ""), "c": list(dict.fromkeys(citations))}, None
