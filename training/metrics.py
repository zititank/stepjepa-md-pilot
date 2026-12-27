"""
Purpose: GSM8k exact numeric match and format checks. Last-number contract.
Inputs: Predicted text and gold answer.
Outputs: Hit flags and extracted numbers.
parse_number strips '$', finds every NUM_RE match, and returns the last match
as Decimal after removing thousands commas. Gold uses the same parser.
NUM_RE accepts an optional sign, comma-grouped or plain digits, and an optional
decimal. Fractions, times, and scientific notation are not parsed as units.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def parse_number(text):
    if text is None:
        return None
    matches = NUM_RE.findall(str(text).replace("$", ""))
    if not matches:
        return None
    raw = matches[-1].replace(",", "")
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def format_valid(text):
    return parse_number(text) is not None


def numeric_match(pred_text, gold):
    pred = parse_number(pred_text)
    gold_n = parse_number(gold)
    return pred is not None and gold_n is not None and pred == gold_n


def failure_category(pred_text, gold):
    text = "" if pred_text is None else str(pred_text).strip()
    if not text:
        return "incomplete"
    if not format_valid(pred_text):
        return "invalid_format"
    if numeric_match(pred_text, gold):
        return "correct"
    return "wrong_numeric"


def accuracy(preds, golds):
    if not golds:
        return 0.0
    hits = sum(int(numeric_match(p, g)) for p, g in zip(preds, golds))
    return hits / len(golds)
