"""Changes that last only for a while: a level that is different for some periods and then returns.

A strike, an outage, a rush before a deadline end again. A jump that stays and a bend are the wrong
shapes for them: the month in which ten times as many trials were registered then reads like a
rise that lasts. The third shape is a spell. The level differs from one position on and up to
another, for every start and every length from one position up to a quarter of all of them.

Statistic. A spell counts only if it describes the series better than whatever else could be told:

    T = min BIC(smooth curve, alone or with a jump, a bend, a hump or one odd period)
        - BIC(smooth curve with the spell)

The curves are those of :class:`natex.sweep.breaks.BreakScanner`. A jump and a bend pay for one
parameter, a spell for a second one because its end is free, and a hump for its width. A slow wave
is a hump, and a spell has to beat it by its two edges.

One period. The smallest spell is a single value, and so is an outlier. Where nothing says how
uncertain a value is, one odd period is no event but noise, and a spell has to last for two at
least. Counts and the averages of many independent rows tell their own noise. There one period can
be enough, if no other one stands out as much.

Null distribution. New series are drawn from the best description without a spell, and the whole
search with every start, length and curve is repeated on each. Permuted residuals would never put
two large ones side by side more often than once in a series, so the shocks are drawn from their
own distribution with the largest ones along a power law (Hill 1975), as large as they are around
their place, and with the autocorrelation that is left next to the spell. Where the noise of the
rows is known it is drawn as such, and only what the values scatter beyond it comes from the shocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from natex.sweep.breaks import (
    LR_CRIT_95,
    BreakScanner,
    BreakTest,
    _lag,
    autocorrelation,
    tail_p_value,
    untestable,
)
from natex.sweep.local import _ar, left_over

SPELL = "spell"
LONGEST = 0.25  # of all positions
GROWTH = 1.35  # from one length that is tried to the next one: 1, 2, 3, 4, 5, 7, 9, 12, 16, ...
STARTS = 6  # that are tried within the length of a spell: one of 24 periods at every fourth place
NARROWEST, WIDEST, WIDER = 6.0, 0.3, 1.4  # humps: positions, share of them, from one to the next
FWHM = 2.3548  # width of a bell at half of its height, in standard deviations
ROWS_INSIDE = 5  # rows that a period needs to say by itself how uncertain its average is
TOP = 8  # one in so many shocks is drawn along a power law
NEAR = 5  # positions on both sides of a spell that its size is measured with at least
PRIOR = 4.0  # rows that the scatter of all periods counts for in that of a single one
SMOOTH = ("smooth", "jump", "kink", "hump")  # what a series can be without a spell
# parameters beyond those of the curve. Where a change begins is free for all of them alike
EXTRA = {"smooth": 0, "jump": 1, "kink": 1, "odd": 1, "hump": 2, "spell": 2, "single": 2,
         "second": 2}


@dataclass(frozen=True)
class Noise:
    """How uncertain every value is, as far as the rows behind it tell."""

    kind: str  # "counts": 2 sqrt(count + 3/8) | "shares": of rows with yes | "averages"
    variance: np.ndarray  # of every value
    rows: np.ndarray  # behind every value

    @property
    def alone(self) -> np.ndarray:
        """The positions whose value can be judged by itself."""
        return np.ones(self.rows.size, bool) if self.kind == "counts" else self.rows >= ROWS_INSIDE


def counted(m: int) -> Noise:
    """The noise of ``m`` counts on the scale of :func:`natex.sweep.designs.counts`."""
    return Noise("counts", np.ones(m), np.full(m, np.inf))


def of_rows(index: np.ndarray, y: np.ndarray, count: np.ndarray) -> Noise | None:
    """The noise of averages over independent rows; None where most periods have few of them.

    A few rows say little about their own scatter, so that of all rows counts for ``PRIOR`` more."""
    m = count.size
    if np.median(count) < ROWS_INSIDE:
        return None
    mean = np.bincount(index, y, m) / count
    inside = np.bincount(index, (y - mean[index]) ** 2, m)
    usual = float(inside.sum()) / max(y.size - m, 1)
    if not usual > 1e-12 * float(np.var(y)):
        return None  # everybody at one value gives the same answer
    share = bool(((y == 0) | (y == 1)).all())
    return Noise("shares" if share else "averages",
                 (inside + PRIOR * usual) / (count - 1 + PRIOR) / count, count)


def lengths(most: int, least: int = 1) -> list[int]:
    """The lengths that are tried: all short ones, and fewer of the long ones."""
    out, k = [], least
    while k <= most:
        out.append(k)
        k = max(k + 1, int(round(k * GROWTH)))
    return out


def _bells(at: np.ndarray, m: int) -> np.ndarray:
    """Humps of every width and place, one per row."""
    j, out, width = np.arange(m), [], NARROWEST
    while width <= max(WIDEST * m, NARROWEST):
        sd = width / FWHM
        centers = np.arange(at[0], at[-1] + 1e-9, max(1.0, sd / 1.5))
        out.append(np.exp(-0.5 * ((j - centers[:, None]) / sd) ** 2))
        width *= WIDER
    return np.concatenate(out)


def _usual(e: np.ndarray, axis: int = -1) -> np.ndarray:
    """The standard deviation of what is left over, from its nine smallest tenths."""
    size = np.sort(np.abs(e), axis=axis)  # NaN last
    known = np.isfinite(size).sum(axis=axis)
    keep = np.maximum(np.ceil(0.9 * known).astype(int), 1)
    total = np.take_along_axis(np.cumsum(np.nan_to_num(size), axis=axis),
                               np.expand_dims(keep - 1, axis), axis).squeeze(axis)
    return total / keep / 0.6573  # the average of a normal variable, without its largest tenth


def _around(e: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """How large shocks are at every place: halfway between those around it and all of them.
    Those ``inside`` a spell do not count."""
    m, half = e.size, max(8, e.size // 8)
    seen = np.where(inside, np.nan, e)
    total = float(_usual(seen))
    width = min(2 * half + 1, m)
    window = np.lib.stride_tricks.sliding_window_view(seen, width)
    near = _usual(window)
    near = np.where(np.isfinite(window).sum(axis=1) >= 5, near, total)
    at = np.clip(np.arange(m) - half, 0, m - width)
    return np.maximum(np.sqrt((near[at] ** 2 + total**2) / 2), 1e-12)


class _Shocks:
    """New shocks like those that were seen, the largest ones along a power law."""

    def __init__(self, z: np.ndarray) -> None:
        n = z.size
        k = max(5, n // TOP)
        order = np.argsort(np.abs(z), kind="stable")
        self.body, self.sign = z[order[: n - k]], np.sign(z[order[n - k:]])
        self.least = max(float(np.abs(self.body[-1])), 1e-12)
        beyond = np.log(np.maximum(np.abs(z[order[n - k:]]) / self.least, 1.0)).sum()
        self.index = float(np.clip((k - 1) / max(beyond, 1e-9), 1.2, 50.0))

    def draw(self, rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
        n = self.body.size + self.sign.size
        pick = rng.integers(0, n, shape)
        top = pick >= self.body.size
        out = self.body[np.where(top, 0, pick)]
        size = self.least * (1 - rng.random(int(top.sum()))) ** (-1 / self.index)
        out[top] = self.sign[pick[top] - self.body.size] * size
        return out


@dataclass(frozen=True)
class _Look:
    """The best model of every kind: its BIC per background and column, and which one it is."""

    bic: dict[str, np.ndarray]
    which: dict[str, np.ndarray]

    def best(self, kind: str) -> np.ndarray:
        return self.bic[kind].min(axis=0)


class SpellScanner:
    """Search for a spell in the series that ``scanner`` was made for; reusable for many outcomes.

    ``ends`` are the first position of a spell and the first one after it, where somebody fixed
    both without looking at this outcome. ``every`` curve is tried as the background, also those
    that the scan for jumps leaves out."""

    def __init__(self, scanner: BreakScanner, *, ends: tuple[int, int] | None = None,
                 every: bool = False) -> None:
        self.scanner = s = scanner
        self.reason, self.ends = s.reason, ends
        if self.reason is not None:
            return
        m, at = s.m, s.position
        self.models = [i for i, mod in enumerate(s.models)
                       if mod.curves is None and (every or s._easy[i])]
        self.pairs = self._pairs()
        if not len(self.pairs):
            self.reason = "no spell leaves enough rows and periods before it and after it"
            return
        size = self.pairs[:, 1] - self.pairs[:, 0]
        self.groups = [(int(k), np.flatnonzero(size == k)) for k in np.unique(size)]
        wide = s.center[-1] - s.center[0]
        u = (s.center - s.center[0]) / wide
        bend = np.clip(u - (s.start[at] - s.center[0])[:, None] / wide, 0, None)
        steps = (np.arange(m) >= np.arange(m + 1)[:, None]).astype(float)  # row p: from p on
        self.shapes = np.r_[steps, bend, _bells(at, m)]
        self.rows = {"jump": at, "kink": m + 1 + np.arange(at.size),
                     "hump": np.arange(m + 1 + at.size, len(self.shapes))}
        self._lagged = {rho: _lag((self.shapes * s.root_w).T, rho).T
                        for rho in {s.models[i].rho for i in self.models}}
        self._prepare()

    def _pairs(self) -> np.ndarray:
        """(first position, first one after it) of every spell that is tried."""
        s = self.scanner
        ok = np.zeros(s.m + 1, dtype=bool)
        ok[s.position] = True
        if self.ends is not None:
            return np.array([self.ends] if ok[list(self.ends)].all() else []).reshape(-1, 2)
        out = []
        for k in lengths(max(int(LONGEST * s.m), 2)):
            first = s.position[:: max(1, k // STARTS)]
            first = first[first + k <= s.m]
            first = first[ok[first + k]]
            out.append(np.c_[first, first + k])
        return np.concatenate(out)

    def _prepare(self) -> None:
        """What every model takes out of every shape, and how much of the shape is left."""
        s, m = self.scanner, self.scanner.m
        a, b = self.pairs.T
        one = np.arange(m)

        def share(raw: np.ndarray, taken: np.ndarray) -> np.ndarray:
            left = raw - (taken**2).sum(axis=1)
            fine = left > 1e-6 * raw
            return np.where(fine, 1.0 / np.where(fine, left, 1.0), 0.0)[:, None]

        self._taken, self._weight = {}, {}
        norm = {rho: (z**2).sum(axis=1) for rho, z in self._lagged.items()}
        both = {rho: tuple(((z[p] - z[q]) ** 2).sum(axis=1) for p, q in ((a, b), (one, one + 1)))
                for rho, z in self._lagged.items()}
        for i in self.models:
            mod = s.models[i]
            taken = self._taken[i] = self._lagged[mod.rho] @ mod.q
            w = {k: share(norm[mod.rho][r], taken[r]) for k, r in self.rows.items()}
            spells, odd = both[mod.rho]
            w["odd"] = share(odd, taken[one] - taken[one + 1])
            pairs = share(spells, taken[a] - taken[b])
            self._weight[i] = w, [pairs[g] for _, g in self.groups]

    # -- likelihoods ---------------------------------------------------------------
    def _look(self, y: np.ndarray, more: float | np.ndarray = 0.0,
              alone: np.ndarray | None = None) -> _Look:
        """The best model of every kind for the columns of ``y``.

        ``more`` is what the scatter inside the positions adds to the sums of squares. ``alone``
        marks the positions at which one period by itself can be a spell; None: nowhere."""
        s, m, b = self.scanner, self.scanner.m, y.shape[1]
        kinds = [*SMOOTH, "odd", "spell", *([] if alone is None else ["single", "second"])]
        bic = {k: np.full((len(self.models), b), np.inf) for k in kinds}
        which = {k: np.zeros((len(self.models), b), dtype=int) for k in kinds}
        floor = 1e-13 * ((y**2).sum(axis=0) + more) + 1e-300
        columns, size = np.arange(b), s._size
        lagged = {rho: _lag(y, rho) for rho in self._lagged}
        raw = {rho: self._lagged[rho] @ v for rho, v in lagged.items()}
        total = {rho: (v**2).sum(axis=0) + more for rho, v in lagged.items()}
        for r, i in enumerate(self.models):
            mod = s.models[i]
            c = mod.q.T @ lagged[mod.rho]
            left = total[mod.rho] - (c**2).sum(axis=0)
            score = raw[mod.rho] - self._taken[i] @ c
            weight, spells = self._weight[i]
            fixed = s._k[i] * np.log(size) - np.log(1 - mod.rho**2)

            def put(kind: str, gain, j=0) -> None:
                bic[kind][r] = fixed + EXTRA[kind] * np.log(size) + size * np.log(
                    np.maximum(left - gain, floor) / size)
                which[kind][r] = j

            def top(kind: str, gains: np.ndarray) -> None:
                j = gains.argmax(axis=0)
                put(kind, gains[j, columns], j)

            put("smooth", 0.0)
            for kind, rows in self.rows.items():
                top(kind, score[rows] ** 2 * weight[kind])
            odd = (score[:m] - score[1: m + 1]) ** 2 * weight["odd"]
            top("odd", odd)
            if alone is not None:
                put("second", np.partition(odd, m - 2, axis=0)[m - 2])
            most, at = np.zeros(b), np.zeros(b, dtype=int)
            for (k, g), w in zip(self.groups, spells):
                single = k == 1 and self.ends is None
                if single and alone is None:
                    continue
                first = self.pairs[g, 0]
                step = first[1] - first[0] if first.size > 1 else 1
                even = first.size < 2 or (np.diff(first) == step).all()
                rows = slice(first[0], first[-1] + 1, step) if even else first
                ends = slice(first[0] + k, first[-1] + k + 1, step) if even else first + k
                gains = score[rows] - score[ends]
                gains *= gains
                gains *= w
                if single:
                    gains[~alone[first]] = 0.0
                j = gains.argmax(axis=0)
                gain = gains[j, columns]
                if single:
                    put("single", gain, g[j])
                    continue
                better = gain > most
                most[better], at[better] = gain[better], g[j][better]
            put("spell", most, at)
        return _Look(bic, which)

    def _lead(self, look: _Look) -> dict[str, np.ndarray]:
        """By how much a spell describes the series better than everything else, in BIC points."""
        others = [look.best(k) for k in SMOOTH]
        if self.ends is not None:
            # both ends were fixed before: neither of them is a free parameter
            return {"spell": np.minimum.reduce(others) - look.best("spell")
                    + np.log(self.scanner._size)}
        if "single" not in look.bic:
            return {"spell": np.minimum.reduce([*others, look.best("odd")]) - look.best("spell")}
        other = np.minimum.reduce(others)
        return {"spell": other - look.best("spell"),
                "single": np.minimum(other, look.best("second")) - look.best("single")}

    # -- the test --------------------------------------------------------------------
    def scan(self, ybar: np.ndarray, rng: np.random.Generator, *, replicas: int = 499,
             noise: Noise | None = None, gap: tuple[np.ndarray, float] | None = None) -> BreakTest:
        """The best spell in the averages ``ybar``, with a p-value that covers the whole search.

        ``noise`` says how uncertain every value is, if the rows tell. ``gap`` is the same for the
        difference of two groups, as :meth:`BreakScanner.scan` takes it: the likelihoods are then
        those of the search for jumps, so that the gains of all shapes can be compared."""
        s = self.scanner
        if self.reason is not None:
            return untestable(SPELL, self.reason, int(s.n))
        scaled = s._scaled(ybar, None, gap)
        if scaled is None:
            return untestable(SPELL, "constant outcome", int(s.n))
        y, more, center, spread = scaled
        alone = None if noise is None else noise.alone
        look = self._look(y, more, alone)
        lead = {k: float(v[0]) for k, v in self._lead(look).items()}
        kind = max(lead, key=lead.get)
        r = int(look.bic[kind][:, 0].argmin())
        i, j = self.models[r], int(look.which[kind][r, 0])
        p = 1.0  # something else is the better description
        if lead[kind] > 0:
            null = _Null(self, y, look, i, self.pairs[j], noise, center, spread)

            def leads(b: int) -> np.ndarray:
                drawn, scatter = null.draw(rng, b)
                some = self._lead(self._look(drawn, scatter, alone))
                return np.maximum.reduce(list(some.values()))

            sup = leads(min(99, replicas))
            for enough, total in ((0.15, replicas), (0.02, 4 * replicas)):
                p = (1 + int((sup >= lead[kind]).sum())) / (sup.size + 1)
                if p > enough or total <= sup.size:
                    break
                sup = np.r_[sup, leads(total - sup.size)]
            size = s._size
            p = tail_p_value(sup, lead[kind], size / max(size - s._k[i] - 3, 1.0))
        pair = self.pairs[j]
        if p == 1.0 and self.ends is None and alone is None and (
                look.best("odd")[0] + np.log(s._size) < look.best("spell")[0]):
            r = int(look.bic["odd"][:, 0].argmin())
            j = int(look.which["odd"][r, 0])
            if np.isin([j, j + 1], s.position).all():
                # one odd period: a change that ends again, though nobody can tell it from noise
                kind, i, pair = "odd", self.models[r], (j, j + 1)
        extra = 2 - EXTRA[kind] - (self.ends is not None)
        gain = float((look.best("smooth") - look.best(kind))[0]) - extra * np.log(s._size)
        return self._result(y, more, i, pair, gain, p)

    def locate(self, ybar: np.ndarray, alone: np.ndarray | None = None
               ) -> tuple[int, int, float] | None:
        """(first position, first one after it, sign) of the best spell, without a p-value."""
        y = np.asarray(ybar, dtype=float)
        if self.reason is not None or not np.ptp(y) > 0:
            return None
        self.scanner._inside = None
        y = ((y - y.mean()) / np.ptp(y) * self.scanner.root_w)[:, None]
        look = self._look(y, 0.0, alone)
        kind = max((k for k in ("spell", "single") if k in look.bic), key=lambda k: -look.best(k)[0])
        r = int(look.bic[kind][:, 0].argmin())
        a, b = self.pairs[int(look.which[kind][r, 0])]
        return int(a), int(b), float(np.sign(self._scores(y, self.models[r]) @ _pair(a, b, y.size)))

    def _scores(self, y: np.ndarray, i: int) -> np.ndarray:
        """The products of the steps from every position on with what model ``i`` leaves over."""
        mod = self.scanner.models[i]
        v = _lag(y, mod.rho)[:, 0]
        return (self._lagged[mod.rho] @ v - self._taken[i] @ (mod.q.T @ v))[: y.size + 1]

    def _result(self, y, more, i: int, pair, gain: float, p: float) -> BreakTest:
        """The answer, with all starts that describe the series about as well."""
        s, mod = self.scanner, self.scanner.models[i]
        a, b = (int(q) for q in pair)
        score, z, taken = self._scores(y, i), self._lagged[mod.rho], self._taken[i]
        first = np.arange(1, b)
        left = ((z[first] - z[b]) ** 2).sum(axis=1) - ((taken[first] - taken[b]) ** 2).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            gains = np.where(left > 1e-9, (score[first] - score[b]) ** 2 / left, 0.0)
        v = _lag(y, mod.rho)[:, 0]
        rest = float(v @ v - ((mod.q.T @ v) ** 2).sum()) + more - gains[a - 1]
        s2 = max(rest / max(s._size - mod.q.shape[1] - 1, 1), 1e-300)
        near = first[(gains[a - 1] - gains) / s2 <= LR_CRIT_95]
        inside = int(s.count[a:b].sum())
        return BreakTest(
            kind=SPELL, cutoff=float(s.start[a]),
            cutoff_ci=(float(s.end[near.min() - 1]), float(s.start[near.max()])),
            gap=(float(s.end[a - 1]), float(s.start[a])), gain=gain, p_value=float(p),
            p_sharp=float(p), df_smooth=mod.df, rho=mod.rho, n=int(s.n),
            n_left=int(s.n) - inside, n_right=inside, end=float(s.start[b]))


def _pair(a: int, b: int, m: int) -> np.ndarray:
    """Picks the spell from the products with all steps: one from ``a`` on less one from ``b`` on."""
    out = np.zeros(m + 1)
    out[a], out[b] = 1.0, -1.0
    return out


class _Null:
    """New series without a spell, as like the one in question as they can be."""

    def __init__(self, scan: SpellScanner, y: np.ndarray, look: _Look, i: int, pair: np.ndarray,
                 noise: Noise | None, center: float, spread: float) -> None:
        self.s = s = scan.scanner
        self.noise, self.center, self.spread = noise, center, spread
        m, at = s.m, np.arange(s.m)
        inside = (at >= pair[0]) & (at < pair[1])

        def fit(design: np.ndarray, rho: float) -> np.ndarray:
            return np.linalg.lstsq(_lag(design, rho), _lag(y, rho)[:, 0], rcond=None)[0]

        # the best description without a spell, on a curve that is one step more flexible. One odd
        # period stands aside: it is part of the noise and no part of the curve
        kind = min(SMOOTH, key=lambda k: look.best(k)[0])
        r = int(look.bic[kind][:, 0].argmin())
        mod = s.models[s._looser(scan.models[r])]
        design = mod.design
        if kind != "smooth":
            shape = scan.shapes[scan.rows[kind][int(look.which[kind][r, 0])]]
            design = np.c_[design, shape * s.root_w]
        full, odd = design, None
        if look.best("odd")[0] < look.best(kind)[0]:
            odd = int(look.which["odd"][int(look.bic["odd"][:, 0].argmin()), 0])
            full = np.c_[design, (at == odd) * s.root_w]
        self.mean = design @ fit(full, mod.rho)[: design.shape[1]]
        # how much periods hang together shows next to the spell, not when it is taken for noise
        own = s.models[s._looser(i)]
        beside = np.c_[own.design, inside * s.root_w]
        self.rho = autocorrelation(y[:, 0] - beside @ fit(beside, own.rho), beside.shape[1] + 1)
        q = np.linalg.qr(_lag(full, mod.rho))[0]
        alone = np.clip(1 - (q**2).sum(axis=1), 0.05, None)
        if odd is not None:
            alone[odd] = 1.0
        shocks = _lag((y[:, 0] - self.mean)[:, None], self.rho)[:, 0] / np.sqrt(alone)
        out = np.zeros(m, dtype=bool)
        if noise is not None:  # the spell is no noise where the noise is known
            out = inside | (np.r_[False, inside[:-1]] & (self.rho > 0.3))
        self.scale = _around(shocks, out)
        self.shocks = _Shocks((shocks / self.scale)[~out])
        self.left = shocks**2
        if noise is not None:
            known = noise.variance * (s.root_w / spread) ** 2
            more = float(np.mean(shocks[~out] ** 2 / known[~out])) * (1 + np.sqrt(0.5 / m))
            self.scale = self.scale * np.sqrt(max(0.0, 1 - 1 / more))

    def draw(self, rng: np.random.Generator, b: int) -> tuple[np.ndarray, float | np.ndarray]:
        """``b`` series, and the scatter inside their positions."""
        s = self.s
        if s._inside is not None:
            return s._noisy(self.mean, self.left, rng, b)
        out = self.shocks.draw(rng, (s.m, b)) * self.scale[:, None]
        out[0] /= np.sqrt(1 - self.rho**2)
        for t in range(1, s.m):
            out[t] += self.rho * out[t - 1]
        out += self.mean[:, None]
        if self.noise is None:
            return out, 0.0
        z, unit = self.noise, self.spread / s.root_w[:, None]
        value = self.center + unit * out
        if z.kind == "counts":
            rate = np.clip((np.maximum(value, 0) / 2) ** 2 - 3 / 8, 0, 1e12)
            value = 2 * np.sqrt(rng.poisson(rate) + 3 / 8)
        elif z.kind == "shares":
            n = z.rows.astype(int)[:, None]
            value = rng.binomial(n, np.clip(value, 0, 1)) / n
        else:
            value += np.sqrt(z.variance)[:, None] * rng.normal(size=value.shape)
        return (value - self.center) / unit, 0.0


# ---------------------------------------------------------------------------------------
# how large it is
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Course:
    """A series with a spell in it, one value per position, in order."""

    at: np.ndarray  # where every position lies
    y: np.ndarray
    weight: np.ndarray
    inside: np.ndarray  # the positions of the spell
    variance: np.ndarray | None = None  # of every value, if the rows behind it tell

    @property
    def distance(self) -> np.ndarray:
        """How far every position is from the spell."""
        own = self.at[self.inside]
        return np.maximum(np.maximum(own[0] - self.at, self.at - own[-1]), 0.0)

    def part(self, keep: np.ndarray) -> Course:
        return Course(self.at[keep], self.y[keep], self.weight[keep], self.inside[keep],
                      None if self.variance is None else self.variance[keep])

    def near(self, width: float) -> Course:
        return self.part(self.distance <= width)


@dataclass(frozen=True)
class SpellSize:
    """The level during a spell against a line through the time before and after it."""

    estimate: float
    se: float
    ci: tuple[float, float]
    p_value: float
    width: float  # how far before and after the spell the line goes
    level: float  # average during the spell
    line: tuple[float, float] = (float("nan"), float("nan"))  # at the first position, slope
    remains: float = float("nan")  # how much of the change is still there afterwards
    n: tuple[int, int] = (0, 0)  # positions beside the spell and during it


def _regress(c: Course, columns: list[np.ndarray], rho: float | None = None):
    """Least squares with autocorrelated noise: (coefficients, covariance, variances, degrees of
    freedom); None when that is impossible.

    The variances are the largest of three: those of equal shocks, those that the residuals show
    where they are (HC2), and the least that the rows behind the values allow. Equal shocks are
    the only thing that is known of a spell of one period, because its residual is zero."""
    X, r = np.stack(columns, axis=1), np.sqrt(c.weight / c.weight.mean())
    rho = left_over(X, c.y, c.weight) if rho is None else rho
    A, v = _ar(X * r[:, None], rho), _ar(c.y * r, rho)
    n, p = A.shape
    if n <= p or np.linalg.matrix_rank(A / np.maximum(np.abs(A).max(axis=0), 1e-300)) < p:
        return None
    pull = np.linalg.pinv(A)
    beta = pull @ v
    rest = v - A @ beta
    own = np.clip(1.0 - np.einsum("ij,ji->i", A, pull), 1e-9, None)
    cov = pull @ pull.T * float(rest @ rest) / (n - p)
    seen = ((pull * np.where(own > 1e-6, rest / np.sqrt(own), 0.0)) ** 2).sum(axis=1)
    if c.variance is None:
        least = np.zeros(p)
    else:
        least = (pull @ _ar(np.diag(r), rho)) ** 2 @ c.variance
    return beta, cov, np.maximum.reduce([np.diag(cov), seen, least]), n - p


def _line(c: Course) -> list[np.ndarray]:
    return [np.ones(c.y.size), c.at - c.at[c.inside][0]]


def _straight(c: Course, rho: float) -> bool:
    """Is the course before and after the spell one straight line?"""
    wide = max(float(c.distance.max()), 1e-300)
    u = (c.at - c.at[c.inside].mean()) / wide
    fit = _regress(c, [np.ones(u.size), u, c.inside.astype(float), u**2, u**3], rho)
    if fit is None:
        return False
    beta, cov, _, dof = fit
    if not np.linalg.cond(cov[3:, 3:]) < 1e12:
        return False
    f = float(beta[3:] @ np.linalg.solve(cov[3:, 3:], beta[3:])) / 2
    return bool(stats.f.sf(f, 2, dof) > 0.15)


def pick_width(c: Course, rho: float) -> float:
    """The longest time before and after a spell in which the course is a straight line."""
    d, own = c.distance, c.at[c.inside]
    before, after = np.sort(d[c.at < own[0]]), np.sort(d[c.at > own[-1]])
    if min(before.size, after.size) < 3:
        return float("nan")
    few, some = (max(float(before[min(k, before.size) - 1]), float(after[min(k, after.size) - 1]))
                 for k in (NEAR, 2 * NEAR))
    widest = max(float(before[-1]), float(after[-1]))
    for width in np.geomspace(widest, some, 8) if widest > some else ():
        if _straight(c.near(width * (1 + 1e-9)), rho):
            return float(width * (1 + 1e-9))
    return min(some if _straight(c.near(some * (1 + 1e-9)), rho) else few, widest) * (1 + 1e-9)


def size(c: Course, *, width: float | None = None, rho: float = 0.0) -> SpellSize:
    """How much the level differs during the spell from what the time around it implies.

    ``rho`` is the autocorrelation that the scan found. It chooses how much of the course is used
    (``width``); the error of the size comes from what is left over there (see
    :func:`natex.sweep.local.left_over`)."""
    nan = float("nan")
    none = SpellSize(nan, nan, (nan, nan), nan, nan, nan)
    if not c.inside.any():
        return none
    width = pick_width(c, rho) if width is None else width
    if not np.isfinite(width):
        return none
    c = c.near(width)
    own = c.at[c.inside]
    late = (c.at > own[-1]).astype(float)
    if min((c.at < own[0]).sum(), late.sum()) < 3:
        return none
    during = c.inside.astype(float)
    fit = _regress(c, [*_line(c), during])
    if fit is None:
        return none
    beta, _, var, dof = fit
    est, se = float(beta[2]), float(np.sqrt(var[2]))
    q = float(stats.t.ppf(0.975, dof))
    stays = _regress(c, [*_line(c), during, late])
    return SpellSize(
        est, se, (est - q * se, est + q * se),
        float(2 * stats.t.sf(abs(est / se), dof)) if se > 0 else nan, float(width),
        float(np.average(c.y[c.inside], weights=c.weight[c.inside])),
        (float(beta[0]), float(beta[1])),
        nan if stays is None or est == 0 else float(stays[0][3]) / est,
        (int((~c.inside).sum()), int(c.inside.sum())))
