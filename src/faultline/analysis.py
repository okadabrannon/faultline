"""Statistical root cause analysis: Pareto, hotspots, change points, environment,
change-log alignment and CAPA effectiveness."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from .data import Dataset, per10k, weekly_counts


# ---------------------------------------------------------------- Pareto
def pareto(ev: pd.DataFrame, by: str, value: str = "cost_usd") -> pd.DataFrame:
    g = ev.groupby(by).agg(events=("event_id", "size"), cost=(value, "sum")).sort_values("cost", ascending=False)
    g["share"] = g.cost / g.cost.sum()
    g["cum_share"] = g.share.cumsum()
    g["vital_few"] = (g.cum_share - g.share) < 0.80
    return g.reset_index()


# ---------------------------------------------------------------- scope & exposure
def product_scope(ds: Dataset, issue_ev: pd.DataFrame, floor: float = 0.05) -> list[str]:
    """Products that can structurally have this issue (e.g. only sensors have bonded caps):
    those whose rate is at least `floor` of the worst product's rate."""
    if "product" not in issue_ev or ds.production is None or "product" not in ds.production:
        return []
    units = ds.production.groupby("product")["units"].sum()
    rate = (issue_ev.groupby("product").size().reindex(units.index).fillna(0) / units)
    keep = rate[rate >= floor * rate.max()].index.tolist()
    return keep if len(keep) < len(units) else []


def _prod(ds: Dataset, scope: dict) -> pd.DataFrame | None:
    if ds.production is None:
        return None
    p = ds.production
    for k, v in scope.items():
        if k == "weeks":
            p = p[p["week"].isin(v)]
        elif k in p.columns:
            p = p[p[k].isin(v if isinstance(v, (list, tuple)) else [v])]
    return p


def _mask(ev: pd.DataFrame, scope: dict) -> pd.Series:
    m = pd.Series(True, index=ev.index)
    for k, v in scope.items():
        if k == "weeks":
            m &= ev["week"].isin(v)
        elif k in ev.columns:
            m &= ev[k].isin(v if isinstance(v, (list, tuple)) else [v])
    return m


# ---------------------------------------------------------------- hotspots
def hotspots(ds: Dataset, issue_ev: pd.DataFrame, scope: dict, min_events: int = 8,
             q_max: float = 0.01, rr_min: float = 1.5) -> pd.DataFrame:
    """Where is this issue over-represented relative to units built there?"""
    prod = _prod(ds, scope)
    ev = issue_ev[_mask(issue_ev, scope)]
    dims = [d for d in ds.dims if d not in scope and (prod is None or d in prod.columns)
            and (prod is None or prod[d].nunique() > 1)]
    rows = []
    n = len(ev)
    if n == 0:
        return pd.DataFrame()
    combos = [(d,) for d in dims] + list(combinations(dims, 2))
    by_prod = None
    if prod is not None and "product" in prod.columns and "product" in ev.columns:
        n_p = ev.groupby("product").size()
        u_p = prod.groupby("product")["units"].sum()
        by_prod = (n_p, u_p)
    for combo in combos:
        obs = ev.groupby(list(combo)).size()
        cols = list(combo)
        if prod is not None and by_prod is not None and "product" not in combo:
            # indirect standardization: expected events given each product's own rate,
            # so a cell is not a "hotspot" just because it builds riskier products
            n_p, u_p = by_prod
            cell = prod.groupby(cols + ["product"])["units"].sum().reset_index()
            cell["exp"] = cell["units"] * cell["product"].map(n_p).fillna(0) / cell["product"].map(u_p)
            expected = cell.groupby(cols)["exp"].sum()
            share = prod.groupby(cols)["units"].sum() / prod["units"].sum()
        elif prod is not None:
            share = prod.groupby(cols)["units"].sum()
            share = share / share.sum()
            expected = share * n
        else:
            share = obs * 0 + 1.0 / len(obs)
            expected = share * n
        for key, o in obs.items():
            kt = key if isinstance(key, tuple) else (key,)
            k = kt if len(kt) > 1 else kt[0]
            e = expected.get(k, np.nan)
            if not e or np.isnan(e):
                continue
            rr = o / e
            p = stats.poisson.sf(o - 1, e)
            rows.append(dict(where=" + ".join(f"{d}={v}" for d, v in zip(combo, kt)),
                             filters=dict(zip(combo, kt)), order=len(combo), events=int(o),
                             expected=float(e), rate_ratio=rr, p=p, unit_share=float(share.get(k, np.nan)),
                             event_share=o / n))
    hs = pd.DataFrame(rows)
    if hs.empty:
        return hs
    hs = hs.sort_values("p")
    m = len(hs)
    hs["q"] = np.minimum.accumulate((hs.p * m / np.arange(1, m + 1))[::-1])[::-1].clip(upper=1)
    hs = hs[(hs.events >= min_events) & (hs.q <= q_max) & (hs.rate_ratio >= rr_min)]
    # a pair is only interesting if it beats both of its single-dimension parents
    keep = []
    singles = {tuple(r.filters.items()): r.rate_ratio for r in hs.itertuples() if r.order == 1}
    for r in hs.itertuples():
        if r.order == 2:
            parents = [singles.get((it,), 1.0) for it in r.filters.items()]
            if r.rate_ratio < 1.5 * max(parents):
                continue
        keep.append(r.Index)
    hs = hs.loc[keep]
    # explain the most events first, break ties with strength
    hs["score"] = hs.event_share * np.log(hs.rate_ratio)
    return hs.sort_values("score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- change points
def _unused_seg_ll(c: np.ndarray, e: np.ndarray) -> float:
    C, E = c.sum(), e.sum()
    if C == 0 or E == 0:
        return 0.0
    return C * np.log(C / E) - C


def changepoints(counts: np.ndarray, expo: np.ndarray, min_size: int = 3, max_cp: int = 5,
                 penalty: float | None = None) -> list[int]:
    """Exact optimal partitioning (Jackson et al. 2005) for a Poisson rate with exposure.
    Minimises -loglik + penalty * #changes over every segmentation. Returns change indices."""
    T = len(counts)
    penalty = penalty if penalty is not None else 2.5 * np.log(max(T, 2))
    cc = np.concatenate([[0.0], np.cumsum(counts)])
    ce = np.concatenate([[0.0], np.cumsum(expo)])

    def cost(a: int, b: int) -> float:
        C, E = cc[b] - cc[a], ce[b] - ce[a]
        return -(C * np.log(C / E) - C) if C > 0 and E > 0 else 0.0

    F = np.full(T + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(T + 1, dtype=int)
    for b in range(min_size, T + 1):
        for a in range(0, b - min_size + 1):
            if a != 0 and a < min_size:
                continue
            v = F[a] + cost(a, b) + penalty
            if v < F[b]:
                F[b], last[b] = v, a
    cps, b = [], T
    while b > 0:
        a = last[b]
        if a > 0:
            cps.append(a)
        b = a
    cps = sorted(cps)
    while len(cps) > max_cp:  # drop the weakest boundary
        gains = []
        bounds = [0] + cps + [T]
        for i in range(1, len(bounds) - 1):
            a, k, b = bounds[i - 1], bounds[i], bounds[i + 1]
            gains.append(cost(a, b) - cost(a, k) - cost(k, b))
        cps.pop(int(np.argmin(gains)))
    return cps


def segments(weeks: pd.DatetimeIndex, counts: np.ndarray, expo: np.ndarray, cps: list[int]) -> pd.DataFrame:
    bounds = [0] + cps + [len(counts)]
    rows = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        rows.append(dict(start=weeks[a], end=weeks[b - 1], weeks=b - a, events=int(counts[a:b].sum()),
                         units=float(expo[a:b].sum()), rate=per10k(counts[a:b].sum(), expo[a:b].sum())))
    return pd.DataFrame(rows)


def series(ds: Dataset, issue_ev: pd.DataFrame, scope: dict) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    weeks = pd.date_range(ds.events.week.min(), ds.events.week.max(), freq="W-MON")
    scope = {k: v for k, v in scope.items() if k != "weeks"}
    ev = issue_ev[_mask(issue_ev, scope)]
    c = weekly_counts(ev, weeks).to_numpy()
    prod = _prod(ds, scope)
    if prod is None:
        e = np.ones(len(weeks)) * 1e4
    else:
        e = prod.groupby("week")["units"].sum().reindex(weeks).fillna(0).to_numpy()
    return weeks, c, e


# ---------------------------------------------------------------- environment
def environment_link(ds: Dataset, weeks, counts, expo) -> dict | None:
    if ds.environment is None:
        return None
    env = ds.environment.set_index("week").reindex(weeks)
    rate = np.where(expo > 0, counts / np.maximum(expo, 1) * 1e4, np.nan)
    best = None
    for col in [c for c in env.columns if env[c].dtype.kind in "fi"]:
        x = env[col].to_numpy()
        ok = ~np.isnan(x) & ~np.isnan(rate)
        if ok.sum() < 12:
            continue
        rho, p = stats.spearmanr(x[ok], rate[ok])
        if best is None or abs(rho) > abs(best["rho"]):
            hi = x[ok] >= np.quantile(x[ok], 0.75)
            lo = x[ok] <= np.quantile(x[ok], 0.25)
            best = dict(variable=col, rho=float(rho), p=float(p),
                        rate_high=float(np.nanmean(rate[ok][hi])), rate_low=float(np.nanmean(rate[ok][lo])),
                        threshold=float(np.quantile(x[ok], 0.75)))
    return best if best and best["rho"] >= 0.4 and best["p"] < 1e-4 else None


# ---------------------------------------------------------------- change log
def _scope_of(text: str) -> dict:
    if not isinstance(text, str) or text.strip().lower() in ("", "all"):
        return {}
    out = {}
    for part in text.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def match_changes(ds: Dataset, change_week: pd.Timestamp, filters: dict, before_weeks: int = 6,
                  after_weeks: int = 2) -> pd.DataFrame:
    if ds.change_log is None:
        return pd.DataFrame()
    cl = ds.change_log.copy()
    lo, hi = change_week - pd.Timedelta(weeks=before_weeks), change_week + pd.Timedelta(weeks=after_weeks)
    cl = cl[(cl.date >= lo) & (cl.date <= hi)]
    rows = []
    for r in cl.itertuples():
        sc = _scope_of(getattr(r, "scope", "all"))
        conflict = any(k in filters and str(filters[k]) != v for k, v in sc.items())
        if conflict:
            continue
        overlap = sum(k in filters and str(filters[k]) == v for k, v in sc.items())
        lead = (change_week - r.date).days / 7
        score = 2.0 * overlap + (1.0 if not sc else 0.0) - 0.15 * abs(lead)
        rows.append(dict(date=r.date, type=r.type, description=r.description, scope=getattr(r, "scope", "all"),
                         weeks_before=round(lead, 1), scope_match=overlap, score=score))
    return pd.DataFrame(rows).sort_values("score", ascending=False) if rows else pd.DataFrame()


# ---------------------------------------------------------------- CAPA effectiveness
def rate_ratio_ci(a: float, ea: float, b: float, eb: float, alpha: float = 0.05):
    """Rate ratio (b/eb)/(a/ea) with an exact conditional (Clopper-Pearson) interval."""
    n = a + b
    if n == 0 or ea == 0 or eb == 0:
        return np.nan, np.nan, np.nan, np.nan
    lo_p = stats.beta.ppf(alpha / 2, b, a + 1) if b > 0 else 0.0
    hi_p = stats.beta.ppf(1 - alpha / 2, b + 1, a) if a > 0 else 1.0
    k = ea / eb
    rr = (b / eb) / (a / ea) if a > 0 else np.inf
    conv = lambda p: p / (1 - p) * k if p < 1 else np.inf
    pval = stats.binomtest(int(b), int(n), eb / (ea + eb)).pvalue
    return rr, conv(lo_p), conv(hi_p), pval


def capa_effectiveness(ds: Dataset, issue_ev_by_code: dict, linked_scope: dict, pre_weeks: int = 12,
                       lag_weeks: int = 2) -> pd.DataFrame:
    if ds.capa is None:
        return pd.DataFrame()
    rows = []
    for c in ds.capa.itertuples():
        code = linked_scope.get(c.capa_id, {}).get("code") or getattr(c, "target_code", "")
        scope = linked_scope.get(c.capa_id, {}).get("scope", {})
        iev = issue_ev_by_code.get(code)
        if iev is None or pd.isna(getattr(c, "implemented", pd.NaT)):
            continue
        weeks, cnt, exp = series(ds, iev, scope)
        impl = pd.Timestamp(c.implemented) - pd.Timedelta(days=pd.Timestamp(c.implemented).weekday())
        i_impl = int(np.searchsorted(weeks, impl))
        i_open = int(np.searchsorted(weeks, pd.Timestamp(c.opened)))
        start = max(0, i_open - pre_weeks)
        cps_pre = [k for k in changepoints(cnt[: i_open + 1], exp[: i_open + 1], max_cp=3)
                   if i_open - 26 <= k <= i_open - 3]
        if cps_pre:  # measure "before" from when the problem started, not a calm period
            start = max(cps_pre)
        pre = slice(start, i_open + 1)
        post = slice(min(len(weeks), i_impl + lag_weeks), len(weeks))
        a, ea, b, eb = cnt[pre].sum(), exp[pre].sum(), cnt[post].sum(), exp[post].sum()
        rr, lo, hi, p = rate_ratio_ci(a, ea, b, eb)
        # recurrence: does the post period contain a low stretch followed by a rebound?
        recur = None
        pc, pe = cnt[post], exp[post]
        if len(pc) >= 8:
            cps = changepoints(pc, pe, min_size=3, max_cp=3)
            seg = segments(weeks[post], pc, pe, cps)
            pre_rate = per10k(a, ea)
            for i in range(1, len(seg)):
                low = seg.rate.iloc[:i].min()
                if seg.rate.iloc[i] >= 0.5 * pre_rate and seg.rate.iloc[i] >= 3 * max(low, 1e-9):
                    recur = dict(date=seg.start.iloc[i], rate=seg.rate.iloc[i], low=low)
                    break
        if recur:
            verdict = "Recurred"
        elif hi < 0.5:
            verdict = "Effective"
        elif hi < 1.0:
            verdict = "Partial"
        else:
            verdict = "Not effective"
        rows.append(dict(capa_id=c.capa_id, title=c.title, issue=code,
                         scope=", ".join(f"{k}={v}" for k, v in scope.items()) or "all",
                         opened=c.opened, implemented=c.implemented,
                         pre_rate=per10k(a, ea), post_rate=per10k(b, eb), rate_ratio=rr, ci_low=lo, ci_high=hi,
                         p=p, reduction=1 - rr if np.isfinite(rr) else np.nan, verdict=verdict,
                         recurred_on=recur["date"] if recur else pd.NaT,
                         recurred_rate=recur["rate"] if recur else np.nan))
    return pd.DataFrame(rows)


def capa_scope(ev: pd.DataFrame, code: pd.Series, dims: list[str], purity: float = 0.9) -> dict:
    """Infer what each CAPA is about from the events QA linked to it."""
    out = {}
    for cid, g in ev[ev.capa_id.ne("")].groupby("capa_id"):
        cc = code.loc[g.index].mode().iat[0]
        scope = {}
        for d in dims:
            vc = g[d].value_counts(normalize=True)
            if len(vc) and vc.iat[0] >= purity and len(g) >= 3:
                scope[d] = vc.index[0]
        # product is usually incidental to the fix; keep it only if nothing else is specific
        for d in ("product", "supplier"):
            if d in scope and len(scope) > 1:
                scope.pop(d)
        out[cid] = dict(code=cc, scope=scope, linked=len(g))
    return out
