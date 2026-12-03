"""McEliece style key structure check.

The checker walks six ordered stages -- parse, support, poly, permutation,
syndrome, verdict -- and stops at the first refusal.

Field: sixteen elements built by the polynomial x^4 + x + 1, so addition is
exclusive or and multiplication walks the log table.  A private key carries a
support of fifteen distinct nonzero elements (every nonzero field element, in
any order), a monic Goppa polynomial of degree two that vanishes on none of
them, and a permutation of the fifteen codeword positions.  The syndrome of an error word is the four element vector whose
power p entry is the sum over the permuted error positions of alpha^p divided by
the polynomial value at alpha.
"""

from __future__ import annotations

import hashlib
from itertools import combinations

ERROR = "invalid mceliece key"

M = 4
FIELD = 1 << M
N = 15
T = 2
K = N - M * T
SYNDROME_LEN = 2 * T

STAGES = ["parse", "support", "poly", "permutation", "syndrome", "verdict"]

_EXP = [0] * (2 * FIELD)
_LOG = [0] * FIELD
_value = 1
for _power in range(FIELD - 1):
    _EXP[_power] = _value
    _LOG[_value] = _power
    _value <<= 1
    if _value & FIELD:
        _value ^= 0x13
for _power in range(FIELD - 1, 2 * FIELD):
    _EXP[_power] = _EXP[_power - (FIELD - 1)]


def parameters():
    """Field, block and stage sizes."""
    return {
        "m": M,
        "field": FIELD,
        "n": N,
        "t": T,
        "k": K,
        "syndrome_len": SYNDROME_LEN,
        "stages": list(STAGES),
    }


def field_mul(left, right):
    """Product in the sixteen element field."""
    if not 0 <= left < FIELD or not 0 <= right < FIELD:
        raise ValueError(ERROR)
    if left == 0 or right == 0:
        return 0
    return _EXP[_LOG[left] + _LOG[right]]


def field_inv(value):
    """Multiplicative inverse, refusing zero."""
    if not 0 < value < FIELD:
        raise ValueError(ERROR)
    return _EXP[(FIELD - 1) - _LOG[value]]


def _pow(value, power):
    result = 1
    for _step in range(power):
        result = field_mul(result, value)
    return result


def _evaluate(poly, point):
    """Horner evaluation over the field."""
    result = 0
    for coefficient in poly:
        result = field_mul(result, point) ^ coefficient
    return result


def validate_support(alphas):
    """Fifteen distinct nonzero field elements -- the full nonzero field."""
    values = [int(item) for item in alphas]
    if len(values) != N:
        raise ValueError(ERROR)
    for value in values:
        if not 0 < value < FIELD:
            raise ValueError(ERROR)
    if len(set(values)) != N:
        raise ValueError(ERROR)
    return values


def validate_poly(poly, alphas):
    """Monic degree two polynomial with no root in the support."""
    coefficients = [int(item) for item in poly]
    if len(coefficients) != T + 1:
        raise ValueError(ERROR)
    for value in coefficients:
        if not 0 <= value < FIELD:
            raise ValueError(ERROR)
    if coefficients[0] != 1:
        raise ValueError(ERROR)
    for alpha in alphas:
        if _evaluate(coefficients, alpha) == 0:
            raise ValueError(ERROR)
    return coefficients


def validate_perm(perm):
    """A permutation of the codeword positions."""
    values = [int(item) for item in perm]
    if len(values) != N:
        raise ValueError(ERROR)
    for value in values:
        if not 0 <= value < N:
            raise ValueError(ERROR)
    if len(set(values)) != N:
        raise ValueError(ERROR)
    return values


def syndrome(alphas, poly, positions):
    """Four element syndrome over the given support positions."""
    out = []
    for power in range(SYNDROME_LEN):
        total = 0
        for position in positions:
            alpha = alphas[position]
            weight = _evaluate(poly, alpha)
            if weight == 0:
                raise ValueError(ERROR)
            total ^= field_mul(_pow(alpha, power), field_inv(weight))
        out.append(total)
    return tuple(out)


def decode(alphas, poly, perm, target):
    """Every error pattern of weight at most t that matches the syndrome."""
    hits = []
    for weight in range(T + 1):
        for combo in combinations(range(N), weight):
            permuted = [perm[item] for item in combo]
            if syndrome(alphas, poly, permuted) == target:
                hits.append(tuple(combo))
    return hits


def check_key(key, error_positions):
    """Full staged check; a refusal keeps only the stages it reached."""
    stages = list(STAGES)
    result = {
        "state": "rejected",
        "stage": "parse",
        "reason": "",
        "stages": ["parse"],
        "candidates": (),
        "digest": None,
    }
    if not isinstance(key, dict):
        result["reason"] = "bad_key"
        return result
    raw_support = key.get("alphas")
    raw_poly = key.get("poly")
    raw_perm = key.get("perm")
    if not all(isinstance(item, (list, tuple)) for item in (raw_support, raw_poly, raw_perm)):
        result["reason"] = "bad_key"
        return result

    result["stage"] = "support"
    try:
        alphas = validate_support(raw_support)
    except ValueError:
        result["stages"] = stages[:2]
        result["reason"] = "bad_support"
        return result

    result["stage"] = "poly"
    try:
        poly = validate_poly(raw_poly, alphas)
    except ValueError:
        result["stages"] = stages[:3]
        result["reason"] = "bad_poly"
        return result

    result["stage"] = "permutation"
    try:
        perm = validate_perm(raw_perm)
    except ValueError:
        result["stages"] = stages[:4]
        result["reason"] = "bad_perm"
        return result

    result["stage"] = "syndrome"
    errors = [int(item) for item in error_positions]
    if len(errors) > T or len(set(errors)) != len(errors):
        result["stages"] = stages[:5]
        result["reason"] = "bad_error"
        return result
    for position in errors:
        if not 0 <= position < N:
            result["stages"] = stages[:5]
            result["reason"] = "bad_error"
            return result
    try:
        target = syndrome(alphas, poly, [perm[item] for item in errors])
        candidates = decode(alphas, poly, perm, target)
    except ValueError:
        result["stages"] = stages[:5]
        result["reason"] = "no_candidate"
        return result
    if tuple(errors) not in candidates:
        result["stages"] = stages[:5]
        result["reason"] = "no_candidate"
        return result

    result["state"] = "recovered"
    result["stage"] = "verdict"
    result["stages"] = stages
    result["candidates"] = tuple(candidates)
    result["digest"] = hashlib.sha256(
        bytes(alphas) + bytes(poly) + bytes(perm) + bytes(target)
    ).digest()
    return result