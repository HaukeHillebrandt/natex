"""Columns that say how a table was made, and not what it is about.

A standard error, the upper end of an interval, a link to the source, a note of the person who
filled in the row: they move when the work on the table changes. That is no effect on the world,
so nobody should look for one there. But notes and links have a use. An event in the world leaves
them alone. If they change on the same day as the outcome, the table was probably filled in
differently from then on.

Names decide, together with the names beside them: "score (low)" is the end of a range only next
to "score (high)" and "score", and a duration is the length of an interview next to ResponseId. A
birth weight, a source of energy and the highest price of a day are none of this. A column that is
only called "weight" says how much a row counts if its average is 1.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from natex.data.parse import parse_numbers

NOTE, PRECISION = "note", "precision"
_NOBODY_KNOWS = re.compile(
    r"unknown|unclear|unspecified|undisclosed|unreported|unrecorded|unavailable|undetermined"
    r"|unclassified|uncategori[sz]ed|unassigned|unconfirmed|unidentified|to be determined|tbd"
    r"|no information"
    r"|not (?:known|specified|disclosed|reported|recorded|determined|classified|stated|assigned"
    r"|identified|yet known)"
    r"|(?:unknown|unspecified|undisclosed|unclear)[,;]? (?:or )?(?:unreleased|unpublished|private"
    r"|proprietary|closed|not public)")
# words about the row itself, wherever they stand in a name
_NOTES = {
    "note", "notes", "footnote", "footnotes", "comment", "comments", "remark", "remarks",
    "url", "urls", "link", "links", "hyperlink", "href", "doi", "bibtex", "screenshot",
    "screenshots",
}
# the same as the whole name, or as its last word after the name of another column
_ALONE = {
    "source", "sources", "reference", "references", "citation", "description", "abstract", "logs",
    "quote", "excerpt", "explanation", "justification",
}
_PHRASES = re.compile(
    r"\b(?:log (?:viewer|file|files)|date added|last (?:modified|updated|edited|changed)"
    r"|(?:modified|updated|edited|entered|added|recorded|checked|verified) (?:by|at|on)$"
    r"|data (?:source|sources|quality)|source (?:type|title|name|file|text|document)"
    r"|estimation method|sheet name|file name|filename|record (?:id|number|status))\b"
    r"|^sources? \d+$|^source for\b|^(?:in|ex)cluded?$|^(?:in|ex)cluded? (?:from|in)\b")
_JUDGED = {"confidence", "certainty", "reliability"}
_SURE = {
    "confident", "likely", "unlikely", "speculative", "unknown", "unverified", "verified",
    "confirmed", "unconfirmed", "certain", "uncertain", "probable", "possible", "estimated",
    "high", "medium", "low", "very high", "very low", "moderate",
}
_ERRORS = re.compile(
    r"\b(?:standard errors?|std err(?:ors?)?|stderrs?|error bars?|margins? of error|moe"
    r"|(?:confidence|prediction|credible|credibility|uncertainty) "
    r"(?:intervals?|bands?|bounds?|limits?|regions?)"
    r"|(?:lower|upper) bounds?|\d\d (?:interval|range)|(?:\d\d )?ci|ci\d\d|lci|uci"
    r"|p ?values?|pvals?)\b")
# the 10th and the 90th percentile of wages are facts, the 5th and the 95th of an estimate a range
_FAR_OUT = re.compile(r"\b(2 5|5|95|97 5)(?:st|nd|rd|th) percentile\b")
_SPREAD = {"se", "ses", "sd", "sds", "std", "stdev", "stdevs", "stddev", "variance", "var"}
_SPREADS = ("standard deviation", "std dev", "st dev")
_LOW, _HIGH = {"low", "lo", "lower", "min", "lb"}, {"high", "hi", "upper", "max", "ub"}
_MIDDLE = {"median", "mean", "average", "mid", "central", "best", "estimate"}
_WEIGHTS = re.compile(
    r"^weights$|\b(?:survey|sampling|sample|person|household|design|probability|analytic"
    r"|replicate|raking|poststratification|statistical) weights?\b"
    r"|^(?:perwt|hhwt|pwgt|[pfai]weight|svywt|asecwt|earnwt|finalwgt|fnlwgt|wtfinl|wtssall|wtssps"
    r"|wgts?)$")
_WEIGHT = re.compile(r"(?:final ?)?(?:weight|wt)s?(?: ?w?\d+| final)?")  # of a parcel, or of a row?
_LASTED = re.compile(r"(?:duration|(?:interview|survey) (?:length|duration|time))(?: in)?"
                     r"(?: sec(?:ond)?s?| min(?:ute)?s?)?")
_ANSWERED = {"response id", "recorded date", "respondent id"}  # a trip has a start and an end, too
_NUMBERED = re.compile(r"\b(?:question|item|row|line|page|record|entry|serial|sequence) "
                       r"(?:number|no|num|nr|index|id|order)\b")


def nobody_knows(level: str | None) -> bool:
    """Does the name of a category say that nobody knows, or wrote down, what a row belongs to?
    "Other" is an answer, and in a poll so is "don't know"."""
    return level is not None and _NOBODY_KNOWS.fullmatch(_plain(str(level))) is not None


def _plain(name: str) -> str:
    """The name in small letters with single spaces: ``Accuracy_SE`` -> "accuracy se"."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    return " ".join(re.findall(r"[^\W_]+", name.lower()))


def _without(name: str, gone: set[str]) -> str:
    return " ".join(w for w in name.split() if w not in gone)


def _says_how_sure(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s):
        return False
    values = {str(v).strip().lower() for v in s.dropna().unique()[:50]}
    return bool(values) and np.mean([v in _SURE for v in values]) >= 0.5


def _averages_one(s: pd.Series) -> bool:
    """The weights of the people in a poll do, and those of parcels do not."""
    x = s if pd.api.types.is_numeric_dtype(s) else parse_numbers(s, comma=True)  # 1,023 is near 1
    x = pd.Series(x, dtype=float).dropna()
    return bool(x.nunique() > 1 and x.min() >= 0 and abs(x.mean() - 1) <= 0.005)


def _in_words(s: pd.Series) -> bool:
    return bool(s.dropna().astype(str).str.contains(r"\d").mean() < 0.5)


def _kind(p: str, every: set[str], values: pd.Series) -> tuple[str, str] | None:
    head, _, last = p.rpartition(" ")

    def beside(start: str) -> bool:
        """Is there another column whose name begins like this?"""
        return bool(start) and any(o != p and (o == start or o.startswith(f"{start} "))
                                   for o in every)

    if set(p.split()) & _NOTES or _PHRASES.search(p) or p in _ALONE or (
            last in _ALONE and head in every):
        return NOTE, "it says where a row comes from or what was noted about it"
    if p in _JUDGED and _says_how_sure(values):
        return NOTE, "it says how sure somebody was of the row"
    if _NUMBERED.search(p):
        return NOTE, "it numbers the rows or the questions"
    if _LASTED.fullmatch(p) and every & _ANSWERED:
        return NOTE, "it says how long the interview took"
    if _ERRORS.search(p):
        return PRECISION, "it says how exact a number is"
    if p in _SPREAD - {"var"} or last in _SPREAD and beside(head) or (
            p.endswith(_SPREADS) and beside(" ".join(p.split()[:-2]))):
        return PRECISION, "it says how much a number scatters"
    open_or_closed = p == "weights" and _in_words(values)  # the weights of a language model
    if _WEIGHTS.search(p) and not open_or_closed or _WEIGHT.fullmatch(p) and _averages_one(values):
        return PRECISION, "it says how much a row counts"
    if (far := _FAR_OUT.search(p)) is not None:
        side = "low" if far[1] in ("2 5", "5") else "high"
        return PRECISION, f"it is the {side} end of a range"
    return None


def record_columns(df: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """Name -> (``NOTE`` or ``PRECISION``, what the column is, in words)."""
    plain = {str(c): _plain(str(c)) for c in df.columns}
    every = set(plain.values())
    out = {}
    ends: dict[str, dict[str, list[str]]] = {}
    for c in df.columns:
        name, p = str(c), plain[str(c)]
        s = df[c] if isinstance(df[c], pd.Series) else df[c].iloc[:, 0]
        if p and (kind := _kind(p, every, s)) is not None:
            out[name] = kind
        for side, words in (("low", _LOW), ("high", _HIGH)):
            if set(p.split()) & words:
                ends.setdefault(_without(p, words), {}).setdefault(side, []).append(name)
    middles = every | {_without(p, _MIDDLE) for p in every if set(p.split()) & _MIDDLE}
    for base, sides in ends.items():  # a low and a high end, and the number between them
        if base in middles and len(sides) == 2:
            for side, names in sides.items():
                for name in names:
                    out.setdefault(name, (PRECISION, f"it is the {side} end of a range"))
    return out


_AREAS = {"country", "countries", "nation", "state", "province", "region", "county", "territory"}


def only_repeats(df: pd.DataFrame) -> dict[str, tuple[str, np.ndarray]]:
    """Column -> another one, and the rows in which it says no more than that one.

    The place of one site is "Paris, France", and that of another is "China", next to the country
    "China": nobody has looked that place up. Only columns whose other cells end with the country
    are such places. The city New York in the state New York is a city, and "Google" as the user
    of what Google owns says something, too."""
    out = {}
    text = {str(c): df[c].astype("string").str.strip().str.casefold() for c in df.columns
            if isinstance(df[c], pd.Series) and not pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_datetime64_any_dtype(df[c])}
    for name, s in text.items():
        listed = s.str.contains(",", regex=False).fillna(False).astype(bool)
        if listed.sum() < 12:
            continue
        ending = s[listed].str.rsplit(",", n=1).str[-1].str.strip()
        for other, t in text.items():
            if not _AREAS & set(_plain(other).split()):
                continue
            same = (s == t).fillna(False).to_numpy(dtype=bool)
            if other != name and same.any() and not same[listed.to_numpy()].any() and (
                    (ending == t[listed]).fillna(False).mean() >= 0.5):
                out[name] = other, same
    return out
