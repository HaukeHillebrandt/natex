"""How numbers and lists are written in sentences, tables and on axes."""

from __future__ import annotations

import numpy as np

MINUS = "\u2212"


def format_number(x: float) -> str:
    """Compact, readable number: 1.2 million, 12,345, 2012, 3.4e25, 0.013."""
    if not np.isfinite(x):
        return "n/a"
    if x < 0:
        return f"{MINUS}{format_number(-x)}"
    if x == 0:
        return "0"
    if x >= 1e15 or x < 1e-4:
        digits, power = f"{x:.1e}".split("e")
        return f"{digits.removesuffix('.0')}e{int(power)}"
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if x >= size:
            return f"{x / size:.3g} {word}"
    if x >= 1000:  # four digits stay together: they are often years
        return f"{x:,.0f}" if round(x) >= 10_000 else f"{x:.0f}"
    if x >= 10 or abs(x - round(x, 2)) < 1e-9:  # a wage of 4.25 is not 4.2
        return f"{x:.3g}"
    return f"{x:.2g}"


def exact_number(x: float) -> str:
    """A value as somebody would write it: 2005, 49.99, 50,000, 1e26."""
    if x < 0:
        return f"{MINUS}{exact_number(-x)}"
    if x < 1e4:
        return f"{x:g}"
    return format_number(x) if x >= 1e9 else f"{x:,.2f}".removesuffix(".00")


def is_short(x: float) -> bool:
    """Whether somebody may have written the value: it has two decimals or six digits at most."""
    return abs(x) >= 1e-4 and bool(
        np.isclose(x, round(x, 2), rtol=1e-12, atol=0) or float(f"{x:g}") == x) or x == 0


def value_text(x: float) -> str:
    """A value of a column: in full when it is short, else rounded."""
    return exact_number(x) if is_short(x) else format_number(x)


def tick_text(x: float) -> str:
    """A number on an axis: 1.25 stays 1.25, where a sentence would say 1.2."""
    if abs(x) >= 10_000 or 0 < abs(x) < 1e-4:
        return format_number(float(f"{x:.4g}"))
    return (f"{x:.4g}" if abs(x) < 1000 else f"{x:.6g}").replace("-", MINUS)


def number_or_dash(x: object) -> str:
    """The number, or a dash when it is missing; never "nan" and never "None"."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        return "\u2014"
    return format_number(float(x)) if np.isfinite(x) else "\u2014"


def any_of(names: list[str], most: int = 4) -> str:
    """A, B or C"""
    if len(names) > most:
        names = [*names[: most - 1], f"{len(names) - most + 1} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def all_of(names: list[str], most: int = 12) -> str:
    """A, B, C and 3 more"""
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def capitalized(s: str) -> str:
    """The sentence with a capital letter; the rest stays as it is."""
    return s[:1].upper() + s[1:]
