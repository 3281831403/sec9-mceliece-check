"""Public smoke tests for the McEliece key structure check."""

from __future__ import annotations

import pytest

from mceliece import (
    FIELD,
    K,
    N,
    STAGES,
    SYNDROME_LEN,
    T,
    check_key,
    decode,
    field_inv,
    field_mul,
    parameters,
    syndrome,
    validate_perm,
    validate_poly,
    validate_support,
)

SUPPORT = list(range(1, N + 1))
POLY = [1, 3, 1]
PERM = [((index * 7) + 3) % N for index in range(N)]
ERRORS = (2, 9)


def key(alpha=None, poly=None, perm=None):
    return {
        "alphas": list(SUPPORT if alpha is None else alpha),
        "poly": list(POLY if poly is None else poly),
        "perm": list(PERM if perm is None else perm),
    }


def test_support_width_and_zero() -> None:
    assert len(validate_support(SUPPORT)) == N
    assert validate_support(list(reversed(SUPPORT))) == list(reversed(SUPPORT))
    with pytest.raises(ValueError):
        validate_support(SUPPORT[:-1] + [SUPPORT[0]])
    with pytest.raises(ValueError):
        validate_support([0] + SUPPORT[1:])
    with pytest.raises(ValueError):
        validate_support(SUPPORT[:-1])
    with pytest.raises(ValueError):
        validate_support(SUPPORT[:-1] + [FIELD])


def test_polynomial_shape_and_monic() -> None:
    assert validate_poly(POLY, SUPPORT) == POLY
    with pytest.raises(ValueError):
        validate_poly([3, 1], SUPPORT)
    with pytest.raises(ValueError):
        validate_poly([0, 3, 1], SUPPORT)
    with pytest.raises(ValueError):
        validate_poly([1, 3, 1, 2], SUPPORT)


def test_root_in_support_and_permutation() -> None:
    with pytest.raises(ValueError):
        validate_poly([1, 1, 0], SUPPORT)
    assert validate_perm(PERM) == PERM
    assert validate_perm(list(range(N))) == list(range(N))
    with pytest.raises(ValueError):
        validate_perm(PERM[:-1] + [0])
    with pytest.raises(ValueError):
        validate_perm(PERM[:-1] + [N])
    with pytest.raises(ValueError):
        validate_perm(PERM[:-1])


def test_syndrome_and_decoding() -> None:
    permuted = [PERM[item] for item in ERRORS]
    target = syndrome(SUPPORT, POLY, permuted)
    assert len(target) == SYNDROME_LEN == 4
    hits = decode(SUPPORT, POLY, PERM, target)
    assert ERRORS in hits
    assert syndrome(SUPPORT, POLY, [0]) != syndrome(SUPPORT, POLY, [1])
    assert syndrome(SUPPORT, POLY, []) == (0, 0, 0, 0)
    assert field_mul(2, 8) == 3 and field_inv(2) == 9
    assert parameters()["n"] == N and parameters()["k"] == K


def test_weight_limit_and_digest() -> None:
    verdict = check_key(key(), ERRORS)
    assert verdict["state"] == "recovered"
    assert verdict["stages"] == STAGES
    assert ERRORS in verdict["candidates"]
    assert verdict["digest"] is not None and len(verdict["digest"]) == 32
    heavy = (1, 4, 7)
    assert check_key(key(), heavy)["reason"] == "bad_error"
    assert check_key(key(), (3, 4))["digest"] != verdict["digest"]
    assert (1, 4) in check_key(key(), (1, 4))["candidates"]
    assert (5,) in check_key(key(), (5,))["candidates"]