"""Is there a sharp break in y along x, and where? Jump or kink, location unknown.

The question behind every design in the sweep is the same: does a variable
change *abruptly* along another one, or just smoothly? Two things make a naive
answer wrong, and this module pays for both:

1. **The search.** The best of a hundred cutoffs always looks impressive.
2. **Curvature.** A curved but smooth relation looks like a break to any model
   that is too stiff (the plain LoRD3 mean-shift scan flags smooth curves).

Statistic. For every smooth background (natural cubic splines with 1..12
degrees of freedom; for data ordered in time also AR(1) errors with several
autocorrelations) fit y with and without one break at every admissible
position. The statistic is the information gain

    G = min_{smooth} BIC(smooth)  -  min_{smooth, c} BIC(smooth + break at c),

i.e. how much better the best curve WITH a break explains the data than the
best curve of ANY flexibility without one.

Null distribution. Wild bootstrap: replicas are drawn from a smooth curve plus
sign-flipped residuals (heteroskedasticity-robust; AR recursion for serial
data) and the ENTIRE search — smoothness, autocorrelation, position — is redone
on every replica, so the p-value covers all of it. The smooth curve is as
flexible as AICc chooses for the model that allows a break, plus one step of
under-smoothing (none for jumps in serial data, where the AR term does that
job): choosing it without the break would let a real jump inflate the
background and hide itself. ``p_sharp`` repeats the test with the
background chosen WITHOUT the break — the hardest null, "a steep but smooth
transition" — and is reported as a robustness check, not used for discovery.

p-values below the replica grid come from an exponential tail fitted to the
largest replicas (rate at least that of a likelihood-ratio tail), which is
what lets a false-discovery-rate correction over thousands of tests work.

Failed computations are NaN with a ``reason``, never 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DF_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12)
RHO_GRID = (0.0, 0.3, 0.6, 0.8, 0.95)
MAX_BINS = 120
_LR_CRIT_95 = 7.35  # Hansen (2000), 95% critical value of the threshold LR statistic


@dataclass(frozen=True)
class BreakTest:
    """Best break of one kind in one series, with its search-adjusted p-value."""

    kind: str  # "jump" | "kink"
    cutoff: float  # first x value on the right-hand side
    cutoff_ci: tuple[float, float]
    gap: tuple[float, float]  # (last x before, first x after)
    gain: float  # BIC gain over the best smooth curve
    p_value: float  # adjusted for the search over position and smoothness
    p_sharp: float  # same, against the most flexible smooth background
    df_smooth: int  # background flexibility of the best break model
    rho: float  # residual autocorrelation of the best break model
    n: int
    n_left: int
    n_right: int
    reason: str | None = None


@dataclass(frozen=True)
class Bins:
    """Equal-count bins of x that never split tied values."""

    index: np.ndarray  # bin of every row
    center: np.ndarray  # mean x per bin
    start: np.ndarray  # smallest x per bin
    end: np.ndarray  # largest x per bin
    count: np.ndarray

    def mean(self, y: np.ndarray) -> np.ndarray:
        return np.bincount(self.index, y, self.count.size) / self.count


def bin_series(x: np.ndarray, max_bins: int = MAX_BINS) -> Bins:
    """Sort x into at most ``max_bins`` equal-count bins, keeping ties together."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    first = np.r_[True, xs[1:] != xs[:-1]]
    uid = np.cumsum(first) - 1
    if uid[-1] + 1 > max_bins:
        start_rank = np.flatnonzero(first)
        coarse = np.unique((start_rank * max_bins) // xs.size, return_inverse=True)[1]
        b = coarse[uid]
    else:
        b = uid
    m = int(b[-1]) + 1
    count = np.bincount(b, minlength=m).astype(float)
    edge = np.r_[True, b[1:] != b[:-1]]
    index = np.empty(xs.size, dtype=np.int64)
    index[order] = b
    return Bins(
        index=index, center=np.bincount(b, xs, m) / count, start=xs[edge],
        end=xs[np.r_[edge[1:], True]], count=count,
    )


def spline_basis(u: np.ndarray, w: np.ndarray, df: int) -> np.ndarray:
    """``df`` natural cubic spline columns (no intercept), knots at weighted quantiles."""
    if df == 1:
        return u[:, None]
    mass = (np.cumsum(w) - 0.5 * w) / w.sum()
    knots = np.interp(np.linspace(0, 1, df + 1), mass, u)
    knots[0], knots[-1] = u[0], u[-1]
    knots = np.unique(knots)
    if knots.size < 3:
        return u[:, None]
    last = knots[-1]

    def d(k: int) -> np.ndarray:
        cubes = np.clip(u - knots[k], 0, None) ** 3 - np.clip(u - last, 0, None) ** 3
        return cubes / (last - knots[k])

    tail = d(knots.size - 2)
    return np.c_[u, np.stack([d(k) - tail for k in range(knots.size - 2)], axis=1)]


def tail_p_value(null: np.ndarray, stat: float) -> float:
    """Bootstrap p-value, extrapolated below the replica grid with an exponential tail."""
    b = null.size
    exceed = int((null >= stat).sum())
    if exceed > 10:
        return (1 + exceed) / (b + 1)
    m = max(20, b // 10)
    top = np.sort(null)[-m:]
    u = float(top[0])
    # A likelihood-ratio statistic decays like exp(-s/2); the 15% margin keeps the
    # extrapolation on the conservative side of the fitted mean excess.
    scale = max(2.0, 1.15 * float((top - u).mean()))
    p = m / b * np.exp(-max(stat - u, 0.0) / scale)
    return float(min(p, 11 / (b + 1)))


def _lag(x: np.ndarray, rho: float) -> np.ndarray:
    """Prais-Winsten transform: turns AR(1) errors into white noise."""
    if rho == 0.0:
        return x
    out = x.copy()
    out[1:] -= rho * x[:-1]
    out[0] *= np.sqrt(1.0 - rho**2)
    return out


@dataclass
class _Model:
    df: int
    rho: float
    design: np.ndarray  # sqrt(w)-scaled smooth design, before the lag transform
    q: np.ndarray  # orthonormal basis of the lagged design
    breaks: dict[str, np.ndarray]  # kind -> unit-norm residualised break regressors (C x M)


class BreakScanner:
    """Precomputed search over one running variable; reusable for many outcomes."""

    def __init__(
        self,
        center: np.ndarray,
        start: np.ndarray,
        count: np.ndarray,
        *,
        end: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        serial: bool = False,
        kinds: tuple[str, ...] = ("jump", "kink"),
        min_side: int | None = None,
        min_bins: int = 4,
        max_df: int = 12,
    ) -> None:
        self.center = np.asarray(center, dtype=float)
        self.start = np.asarray(start, dtype=float)
        self.end = self.center if end is None else np.asarray(end, dtype=float)
        self.count = np.asarray(count, dtype=float)
        self.kinds = kinds
        # One extra step of background flexibility (see the module docstring), except for
        # jumps in serial data: there the AR(1) term already absorbs leftover curvature.
        self.undersmooth = {"jump": 0 if serial else 1, "kink": 1}
        m = self.m = self.center.size
        n = self.n = float(self.count.sum())
        w = self.count if weights is None else np.asarray(weights, dtype=float)
        self.root_w = np.sqrt(w / w.mean())
        self.models: list[_Model] = []
        self.position = np.zeros(0, dtype=int)
        self.reason: str | None = None
        if m < 10:
            self.reason = f"only {m} distinct positions (need 10)"
            return
        if min_side is None:
            min_side = int(np.clip(0.03 * n, 10, 40))
        left = np.cumsum(self.count)[:-1]
        j = np.arange(1, m)
        ok = (left >= min_side) & (n - left >= min_side) & (j >= min_bins) & (m - j >= min_bins)
        self.position = j[ok]
        if self.position.size == 0:
            self.reason = f"no cutoff leaves {min_side} rows and {min_bins} positions on both sides"
            return
        lo, hi = self.center[0], self.center[-1]
        u = (self.center - lo) / (hi - lo)
        at = (self.start[self.position] - lo) / (hi - lo)
        regressors = {}
        if "jump" in kinds:
            regressors["jump"] = (np.arange(m)[None, :] >= self.position[:, None]).astype(float)
        if "kink" in kinds:
            regressors["kink"] = np.clip(u[None, :] - at[:, None], 0, None)
        rw = self.root_w[:, None]
        for rho in RHO_GRID if serial else (0.0,):
            for df in [k for k in DF_GRID if k <= max(1, min(max_df, m // 6))]:
                design = np.c_[np.ones(m), spline_basis(u, w, df)] * rw
                q, r = np.linalg.qr(_lag(design, rho))
                diag = np.abs(np.diag(r))
                keep = diag > 1e-9 * diag.max()
                q = q[:, keep]
                breaks = {}
                for kind, z in regressors.items():
                    zs = _lag(z.T * rw, rho).T
                    res = zs - (zs @ q) @ q.T
                    norm = np.sqrt((res**2).sum(axis=1))
                    good = norm > 1e-6 * np.sqrt((zs**2).sum(axis=1))
                    breaks[kind] = np.where(
                        good[:, None], res / np.where(good, norm, 1.0)[:, None], 0.0
                    )
                self.models.append(_Model(df, rho, design[:, keep], q, breaks))
        self._rho = np.array([mod.rho for mod in self.models])
        self._k = np.array([mod.q.shape[1] + (mod.rho > 0) for mod in self.models], dtype=float)

    # -- likelihoods ---------------------------------------------------------------
    def _ssr(self, y: np.ndarray):
        """Residual sums of squares of every model with and without its best break."""
        b = y.shape[1]
        shape = (len(self.models), b)
        smooth = np.empty(shape)
        broken = {k: np.empty(shape) for k in self.kinds}
        where = {k: np.empty(shape, dtype=int) for k in self.kinds}
        lagged = {rho: _lag(y, rho) for rho in set(self._rho.tolist())}
        total = {rho: (v**2).sum(axis=0) for rho, v in lagged.items()}
        cols = np.arange(b)
        for i, mod in enumerate(self.models):
            v = lagged[mod.rho]
            smooth[i] = total[mod.rho] - ((mod.q.T @ v) ** 2).sum(axis=0)
            for kind, z in mod.breaks.items():
                g = (z @ v) ** 2
                j = g.argmax(axis=0)
                where[kind][i] = j
                broken[kind][i] = smooth[i] - g[j, cols]
        return smooth, broken, where, (y**2).sum(axis=0)

    def _ic(self, ssr: np.ndarray, total: np.ndarray, extra: int, criterion: str) -> np.ndarray:
        m = self.m
        k = self._k + extra
        if criterion == "bic":
            penalty = k * np.log(m)
        else:
            penalty = 2 * k + 2 * k * (k + 1) / np.maximum(m - k - 1, 1)
        floor = 1e-13 * total + 1e-300
        fit = m * np.log(np.maximum(ssr, floor) / m)
        return fit + (penalty - np.log(1 - self._rho**2))[:, None]

    def _replicas(self, y: np.ndarray, i: int, rng: np.random.Generator, b: int) -> np.ndarray:
        """Smooth curve of model ``i`` plus sign-flipped (AR-filtered) residuals."""
        mod = self.models[i]
        v = _lag(y, mod.rho)
        beta = np.linalg.lstsq(_lag(mod.design, mod.rho), v, rcond=None)[0]
        e = (v - _lag(mod.design, mod.rho) @ beta)[:, 0]
        leverage = (mod.q**2).sum(axis=1)
        e = e / np.sqrt(np.clip(1.0 - leverage, 0.05, None))
        shocks = e[:, None] * (rng.integers(0, 2, size=(self.m, b)) * 2.0 - 1.0)
        if mod.rho > 0:
            noise = np.empty_like(shocks)
            noise[0] = shocks[0] / np.sqrt(1.0 - mod.rho**2)
            for t in range(1, self.m):
                noise[t] = mod.rho * noise[t - 1] + shocks[t]
            shocks = noise
        return mod.design @ beta + shocks

    def _null_gain(self, y: np.ndarray, i: int, rng: np.random.Generator, b: int):
        smooth, broken, _, total = self._ssr(self._replicas(y, i, rng, b))
        base = self._ic(smooth, total, 0, "bic").min(axis=0)
        return {k: base - self._ic(broken[k], total, 1, "bic").min(axis=0) for k in self.kinds}

    def _looser(self, i: int, step: int) -> int:
        """Index of the model with the same autocorrelation and ``step`` more flexibility."""
        same = [j for j, mod in enumerate(self.models) if mod.rho == self.models[i].rho]
        return same[min(same.index(i) + step, len(same) - 1)]

    # -- the test --------------------------------------------------------------------
    def scan(
        self, ybar: np.ndarray, rng: np.random.Generator, *, replicas: int = 499
    ) -> dict[str, BreakTest]:
        """Best jump and best kink in the binned means ``ybar`` with adjusted p-values."""
        if self.reason is not None:
            return {k: _untestable(k, self.reason, int(self.n)) for k in self.kinds}
        y = np.asarray(ybar, dtype=float)
        spread = float(np.ptp(y))
        if not spread > 1e-12 * max(float(np.abs(y).max()), 1e-300):
            return {k: _untestable(k, "constant outcome", int(self.n)) for k in self.kinds}
        y = ((y - y.mean()) / spread * self.root_w)[:, None]
        smooth, broken, where, total = self._ssr(y)
        base = float(self._ic(smooth, total, 0, "bic").min())
        hardest = int(self._ic(smooth, total, 0, "aicc")[:, 0].argmin())
        first = min(99, replicas)
        drawn: dict[tuple[int, int], dict[str, np.ndarray]] = {}

        def null(i: int, b: int) -> dict[str, np.ndarray]:
            if (i, b) not in drawn:
                drawn[i, b] = self._null_gain(y, i, rng, b)
            return drawn[i, b]

        out: dict[str, BreakTest] = {}
        for kind in self.kinds:
            ic = self._ic(broken[kind], total, 1, "bic")[:, 0]
            best = int(ic.argmin())
            gain = base - float(ic[best])
            p = p_sharp = 1.0  # a smooth curve is already the better description
            if gain > 0:
                background = self._looser(
                    int(self._ic(broken[kind], total, 1, "aicc")[:, 0].argmin()),
                    self.undersmooth[kind],
                )
                sup = null(background, first)[kind]
                p = p_sharp = (1 + int((sup >= gain).sum())) / (sup.size + 1)
                if p <= 0.15 and replicas > first:
                    sup = np.r_[sup, null(background, replicas - first)[kind]]
                p = tail_p_value(sup, gain)
                p_sharp = p
                if p <= 0.05 and hardest != background:
                    p_sharp = max(p, tail_p_value(null(hardest, max(199, first))[kind], gain))
            out[kind] = self._result(kind, best, y, where[kind][best, 0], gain, p, p_sharp)
        return out

    def locate(self, ybar: np.ndarray, kind: str) -> tuple[float, float]:
        """Position and sign of the best break, without a p-value (for sample splitting)."""
        y = np.asarray(ybar, dtype=float)
        if self.reason is not None or not np.ptp(y) > 0:
            return float("nan"), float("nan")
        y = ((y - y.mean()) / np.ptp(y) * self.root_w)[:, None]
        _, broken, where, total = self._ssr(y)
        best = int(self._ic(broken[kind], total, 1, "bic")[:, 0].argmin())
        mod, j = self.models[best], where[kind][best, 0]
        sign = float(np.sign(mod.breaks[kind][j] @ _lag(y, mod.rho)[:, 0]))
        return float(self.start[self.position[j]]), sign

    def _result(self, kind, best, y, j, gain, p, p_sharp) -> BreakTest:
        mod = self.models[best]
        v = _lag(y, mod.rho)[:, 0]
        res = v - mod.q @ (mod.q.T @ v)
        profile = (res**2).sum() - (mod.breaks[kind] @ v) ** 2
        s2 = max(float(profile[j]) / max(self.m - mod.q.shape[1] - 1, 1), 1e-300)
        inside = np.flatnonzero((profile - profile[j]) / s2 <= _LR_CRIT_95)
        at = self.position[j]
        left = int(self.count[:at].sum())
        return BreakTest(
            kind=kind, cutoff=float(self.start[at]),
            # the threshold sits anywhere after the last left-hand x of the earliest position
            cutoff_ci=(
                float(self.end[self.position[inside[0]] - 1]),
                float(self.start[self.position[inside[-1]]]),
            ),
            gap=(float(self.end[at - 1]), float(self.start[at])),
            gain=gain, p_value=float(p), p_sharp=float(p_sharp), df_smooth=mod.df, rho=mod.rho,
            n=int(self.n), n_left=left, n_right=int(self.n) - left,
        )


def _untestable(kind: str, reason: str, n: int) -> BreakTest:
    nan = float("nan")
    return BreakTest(
        kind=kind, cutoff=nan, cutoff_ci=(nan, nan), gap=(nan, nan), gain=nan, p_value=nan,
        p_sharp=nan, df_smooth=0, rho=nan, n=n, n_left=0, n_right=0, reason=reason,
    )


def scan_breaks(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    *,
    serial: bool = False,
    kinds: tuple[str, ...] = ("jump", "kink"),
    max_bins: int = MAX_BINS,
    replicas: int = 499,
) -> dict[str, BreakTest]:
    """Scan raw rows (x, y) for a jump and a kink at an unknown position.

    ``serial=True`` when x is time: residuals may then be autocorrelated.
    Rows with a missing x or y are dropped.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 20:
        return {k: _untestable(k, f"only {int(ok.sum())} complete rows (need 20)", int(ok.sum()))
                for k in kinds}
    b = bin_series(x[ok], max_bins)
    scanner = BreakScanner(b.center, b.start, b.count, end=b.end, serial=serial, kinds=kinds)
    return scanner.scan(b.mean(y[ok]), rng, replicas=replicas)
