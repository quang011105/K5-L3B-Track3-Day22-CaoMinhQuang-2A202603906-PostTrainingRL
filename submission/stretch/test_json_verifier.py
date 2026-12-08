"""Tests for Bonus S3 strict JSON verifier (duplicate keys, bools, bad values)."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 12}', "12", 1.0),
        ('  {\n  "net_quantity": 0\n}  ', "0", 1.0),
        ('{"net_quantity": -45}', "-45", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer, False) == expected


@pytest.mark.parametrize(
    "text,answer",
    [
        # Duplicate keys: naive json.loads keeps the last value (12) and passes!
        ('{"net_quantity": 99, "net_quantity": 12}', "12"),
        # Identical duplicate keys must also be rejected.
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        # Duplicate nested key when extra keys are checked by object_pairs_hook.
        ('{"meta": {"a": 1, "a": 2}, "net_quantity": 12}', "12"),
    ],
)
def test_rejects_duplicate_keys(text, answer):
    assert parse_json_net_quantity(text, allow_extra_keys=True) is None
    assert verify_json_net_quantity(text, answer, False) == 0.0
    assert verify_json_net_quantity(text, answer, False, allow_extra_keys=True) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        # In Python, True == 1 and False == 0 and isinstance(True, int) is True.
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_rejects_booleans(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, False) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),
        ('{"net_quantity": -12}', "12", False),
        ('{"net_quantity": "12"}', "12", False),
        ('{"net_quantity": 12.0}', "12", False),
        ('{"net_quantity": null}', "0", False),
        ('{"net_quantity": [12]}', "12", False),
        ('{"quantity": 12}', "12", False),
        ('{"net_quantity": 12, "extra": 0}', "12", False),
        ('[{"net_quantity": 12}]', "12", False),
        ('Kết quả:\n{"net_quantity": 12}', "12", False),
        ('```json\n{"net_quantity": 12}\n```', "12", False),
        ('{"net_quantity": NaN}', "0", False),
        ('{"net_quantity": 12}', "12", True),
    ],
)
def test_rejects_wrong_values_types_and_truncated(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0


def test_invalid_verifier_arguments():
    with pytest.raises(ValueError):
        verify_json_net_quantity('{"net_quantity": 12}', "012", False)
    with pytest.raises(ValueError):
        verify_json_net_quantity('{"net_quantity": 12}', "12", 0)  # type: ignore[arg-type]

