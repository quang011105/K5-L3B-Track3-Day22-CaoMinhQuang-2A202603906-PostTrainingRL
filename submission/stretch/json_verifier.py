"""Bonus S3: Strict JSON output verifier for the ``net_quantity`` field."""

import json
import re

_INT_RE = re.compile(r"0|-?[1-9][0-9]*")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def parse_json_net_quantity(text: str, *, allow_extra_keys: bool = False) -> int | None:
    """Parse a JSON object containing an integer ``net_quantity`` field.

    Rejects duplicate keys (including nested objects), booleans, floats,
    strings, non-finite constants, extra keys (by default), and surrounding
    non-JSON prose.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None
    if not allow_extra_keys and set(parsed.keys()) != {"net_quantity"}:
        return None
    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Return 1.0 iff ``text`` is valid non-truncated JSON matching ``answer``."""
    if not isinstance(answer, str) or not _INT_RE.fullmatch(answer):
        raise ValueError("Answer must be a canonical integer string.")
    if type(truncated) is not bool:
        raise ValueError("truncated must be a bool.")
    if truncated:
        return 0.0
    parsed = parse_json_net_quantity(text, allow_extra_keys=allow_extra_keys)
    if parsed is None:
        return 0.0
    return 1.0 if parsed == int(answer) else 0.0

