"""Extract cited numbers and calculate a scalar answer from a restricted expression."""
import ast
import json
import operator
import re
from decimal import Decimal, DecimalException, localcontext

MISSING = {"a": "MISSING_EVIDENCE", "c": []}
INSTRUCTIONS = (
    "Read only the numbered filing excerpts. Match the requested metric, company, fiscal "
    "period, and units. Identify every source value needed before choosing the calculation. "
    "Give each value a short verbatim quote that contains the number and identifies its row "
    "or meaning. Use x1, x2, and so on in the order of the operands. For a lookup use x1. "
    "For a calculation return a formula in those variables. Convert units explicitly. "
    "For percentage results multiply the ratio by 100 in the expression and set percent "
    "to true. If an operand is missing or the period cannot be verified, return an empty "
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
NUMBER = re.compile(
    r"(?<![\w.,])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.,])"
)
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv}
CONSTANTS = {1, 2, 100, 1_000, 1_000_000, 1_000_000_000}


def normalize_text(text):
    return " ".join(text.casefold().replace("−", "-").split())


def decimal_value(text):
    return Decimal(text.replace(",", "").replace("−", "-"))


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


def check_output(raw, excerpts):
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
    evidence = {p["id"]: normalize_text(p["text"]) for p in excerpts}
    variables, citations = {}, []
    for pos, operand in enumerate(operands, 1):
        if not isinstance(operand, dict):
            return {}, "invalid_shape"
        val, quote, excerpt_id = (operand.get(k) for k in ("value", "quote", "excerpt_id"))
        if (not isinstance(val, str) or not NUMBER.fullmatch(val.strip())
                or not isinstance(quote, str) or type(excerpt_id) is not int):
            return MISSING.copy(), "invalid_operand"
        quote = normalize_text(quote)
        if len(quote) > 300 or not re.search(r"[a-z]{2,}", quote) or quote not in evidence.get(excerpt_id, ""):
            return MISSING.copy(), "quote_not_in_excerpt"
        value = decimal_value(val.strip())
        if value not in {decimal_value(m.group()) for m in NUMBER.finditer(quote)}:
            return MISSING.copy(), "number_not_in_quote"
        variables[f"x{pos}"] = value
        citations.append(excerpt_id)
    try:
        value = calculate(expression, variables)
    except (SyntaxError, ValueError, DecimalException):
        return MISSING.copy(), "invalid_formula"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return {"a": text + ("%" if percent else ""), "c": list(dict.fromkeys(citations))}, None
