"""How numbers and lists are written in sentences, tables and on axes."""

from __future__ import annotations

import re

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


def _last_digit(x: float) -> float:
    """What one unit of the last digit is worth in ``format_number(x)``, 0 if nothing is cut off."""
    x = abs(x)
    if x == float(f"{x:.3g}") if x >= 10 else abs(x - round(x, 2)) < 1e-9:
        return 0.0
    if 1000 <= x < 1e6:
        return 1.0
    return 10.0 ** (np.floor(np.log10(x)) - (1 if x >= 1e15 or x < 10 else 2))


def apart(a: float, b: float) -> tuple[str, str]:
    """Two numbers, with as many digits as it takes to see by how much they differ: 11.62 and
    11.65, not twice 11.6."""
    a, b = float(a), float(b)
    gap = abs(b - a)
    if not np.isfinite(gap) or gap <= 1e-6 * max(abs(a), abs(b)) or (
            max(_last_digit(a), _last_digit(b)) <= gap / 2):
        return format_number(a), format_number(b)
    step = 10.0 ** np.floor(np.log10(gap / 2))
    return _to_step(a, step), _to_step(b, step)


def _to_step(x: float, step: float) -> str:
    """A number rounded to multiples of ``step``, a power of ten."""
    if x < 0:
        return f"{MINUS}{_to_step(-x, step)}"
    if x >= 1e15 or 0 < x < 1e-4:
        power = np.floor(np.log10(x))
        return f"{x / 10.0**power:.{max(int(power - np.log10(step)), 0)}f}e{int(power)}"
    size, word = next((q for q in ((1e12, " trillion"), (1e9, " billion"), (1e6, " million"))
                       if x >= q[0]), (1.0, ""))
    digits = max(int(round(np.log10(size / step))), 0)
    return f"{x / size:{',' if x >= 10_000 else ''}.{digits}f}{word}"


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


def all_of(names: list[str], most: int = 12) -> str:
    """A, B, C and 3 more"""
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def any_of(names: list[str], most: int = 4) -> str:
    """A, B or C"""
    if len(names) > most:
        names = [*names[: most - 1], f"{len(names) - most + 1} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def one_of(things: str) -> str:
    """The singular of a plain plural: "row", "country", "rows of both sides" stays as it is."""
    if things.endswith("ies"):
        return things[:-3] + "y"
    return things.removesuffix("s") if not things.endswith("ss") else things


def capitalized(s: str) -> str:
    """The sentence with a capital letter; the rest stays as it is."""
    return s[:1].upper() + s[1:]


def name_first(name: str) -> str:
    """The name of a column at the start of a sentence. It is written as in the table, and marked
    where it begins small: “cgrant” switches on."""
    return f"“{name}”" if name[:1].islower() else name


def are_many(name: str) -> bool:
    """Does a name stand for several things: "sanctions are", but "the tax is", "status is"?"""
    return " = " not in name and not name.lower().endswith("news") and (
        re.search("[a-z][^aius]s$", name) is not None)
