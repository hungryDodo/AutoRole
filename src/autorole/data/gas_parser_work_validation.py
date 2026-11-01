"""Independent cost-admission checker for successful ASCII parser work records."""
from __future__ import annotations

import hashlib

from .gas_ascii_member_parser import I64_MAX, WORK_CONVENTION
from .gas_ascii_member_validation import _replay, validate_ascii_member_record


_KEYS = {"exponent_accumulate_steps", "saturated_exponent_steps", "exponent_sign_normalizations",
         "exponent_fraction_normalizations", "coefficient_multiplications", "coefficient_adds",
         "checked_accumulator_comparisons", "decimal_scale_multiplications", "decimal_scale_guard_comparisons",
         "ties_even_comparisons", "ties_even_increment_attempts", "ties_even_increment_adds",
         "round_overflow_comparisons", "integer_divisions", "adjusted_exponent_preparations",
         "constructor_bound_validations", "positivity_validations", "digit_bound_validations",
         "microkohm_range_validations", "scale_cut_preparations", "scale_branch_selections",
         "fractional_rounding_preparations"}


def _fail(message): raise ValueError("parser work: " + message)


def _expected(token, parser_record):
    scalar, prefix, _, branch = _replay(token, parser_record["compatibility_counts"])
    clean = token.replace(b"_", b"")
    body = clean[1:] if clean[:1] in (b"+", b"-") else clean
    exponent_text = b""
    if b"e" in body.lower(): exponent_text = body.lower().split(b"e", 1)[1].lstrip(b"+-")
    saturated = 0; accumulated = 0; value = 0; overflow = False
    for byte in exponent_text:
        if accumulated >= 300_000_000_000_000_000: saturated += 1
        else: accumulated = accumulated * 10 + byte - 48
    exp_steps = len(exponent_text) - saturated
    length, exponent = scalar["coefficient_digits"], scalar["effective_exponent"]
    scale, cut = exponent + 6, length + exponent + 6
    work = {key: 0 for key in _KEYS}
    work.update(exponent_accumulate_steps=exp_steps, saturated_exponent_steps=saturated,
                exponent_sign_normalizations=int(b"e-" in body.lower()), exponent_fraction_normalizations=1,
                adjusted_exponent_preparations=1, constructor_bound_validations=1, positivity_validations=1,
                digit_bound_validations=1, microkohm_range_validations=1, scale_cut_preparations=1,
                scale_branch_selections=1)
    retained = length if scale >= 0 else max(0, cut)
    parity = 0
    for byte in prefix[:retained]:
        digit = byte; parity = digit & 1
        if not overflow:
            work["checked_accumulator_comparisons"] += 1
            if value > 922337203685477580: overflow = True
            else:
                work["checked_accumulator_comparisons"] += 1
                if value == 922337203685477580:
                    work["checked_accumulator_comparisons"] += 1
                    if digit > 7: overflow = True
            if not overflow:
                value = value * 10 + digit; work["coefficient_multiplications"] += 1; work["coefficient_adds"] += 1
    if scale >= 0:
        for _ in range(scale):
            if not overflow:
                work["decimal_scale_guard_comparisons"] += 1
                if value > 922337203685477580: overflow = True
                else: value *= 10; work["decimal_scale_multiplications"] += 1
    elif branch == "fractional_scale":
        work["fractional_rounding_preparations"] = 1
        first = prefix[cut] if cut >= 0 else 0
        sticky = any(byte != 0 for byte in prefix[cut + 1:]) if cut >= 0 else False
        work["ties_even_comparisons"] = 2 if first>5 else 3
        above, equal = first > 5 or first == 5 and sticky, first == 5 and not sticky
        if above or equal and parity:
            work["ties_even_increment_attempts"] = 1
            if not overflow: work["round_overflow_comparisons"] = 1
            if not overflow and value != I64_MAX: work["ties_even_increment_adds"] = 1
    return work, branch


def validate_parser_work(work, parser_record):
    """Validate one accepted parser-work event; failures are not cost-admissible."""
    normalized = validate_ascii_member_record(parser_record)
    if not isinstance(work, dict) or set(work) != {"source", "token_sha256", "outcome", "result_microkohm", "grammar_branch", "counts", "convention"}: _fail("schema differs")
    if work["source"] != "src/autorole/data/gas_ascii_member_parser.py" or work["convention"] != WORK_CONVENTION: _fail("source/convention differs")
    if work["outcome"] != "accepted": _fail("error work is not cost-admissible")
    if type(work['result_microkohm'])is not int:_fail('result type differs')
    if work["token_sha256"] != normalized["token_sha256"] or work["grammar_branch"] != normalized["grammar_branch"] or work["result_microkohm"] != normalized["result_microkohm"]: _fail("record binding differs")
    counts = work["counts"]
    if not isinstance(counts, dict) or set(counts) != _KEYS or any(type(value) is not int or value < 0 for value in counts.values()): _fail("count schema differs")
    token = bytes.fromhex(normalized["token_hex"])
    expected, branch = _expected(token, normalized)
    if branch != work["grammar_branch"] or counts != expected: _fail("named primitive replay differs")
    arithmetic={'coefficient_multiplications','coefficient_adds','checked_accumulator_comparisons','decimal_scale_multiplications','decimal_scale_guard_comparisons','ties_even_comparisons','ties_even_increment_adds','round_overflow_comparisons','integer_divisions'}
    preparation = {key: counts[key] for key in _KEYS-arithmetic}
    return {"numeric_adds": counts["coefficient_adds"] + counts["ties_even_increment_adds"],
            "numeric_comparisons": counts["checked_accumulator_comparisons"] + counts["decimal_scale_guard_comparisons"] + counts["ties_even_comparisons"] + counts["round_overflow_comparisons"],
            "nonMAC_multiplications": counts["coefficient_multiplications"] + counts["decimal_scale_multiplications"],
            "fractional_rounding_events": counts["fractional_rounding_preparations"],
            "preparation_event_counts": preparation}


__all__ = ["validate_parser_work"]
