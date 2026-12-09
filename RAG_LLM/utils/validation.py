"""
utils/validation.py

Strict argument checks shared by the services. Python treats True and False as the integers 1 and 0, so
isinstance(True, int) is True; these helpers reject booleans explicitly.
"""

import math
from typing import Any


def strict_int(name: str, value: Any, minimum: int = 1, maximum: int = None) -> int:
    """Returns value if it is a real int (not a bool) within [minimum, maximum]; raises ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{name} must be {bound}, got {value}.")
    return value


def finite_number(name: str, value: Any) -> float:
    """Returns value as float if it is a finite int or float (not a bool); raises ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    try:
        result = float(value)              # a huge int raises OverflowError here instead of somewhere later
    except OverflowError:
        raise ValueError(f"{name} is too large to be a finite number.") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return result
