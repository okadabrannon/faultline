"""Per-issue investigation and the evidence-backed 5 Whys."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import analysis as A
from .data import Dataset, per10k

VERIFY = {
    "Materials": "Pull retained samples from the suspect lots, check material certs and incoming test data, and run a side-by-side with a known-good lot.",
    "Machines": "Pull maintenance and calibration logs for the equipment, check tool output against a reference, and confirm the PM interval.",
    "Methods": "Walk the current procedure on the floor, compare it with the prior revision, and check training sign-offs for the change.",
    "Measurement": "Run a gauge R&R, check the calibration record, and re-measure a sample of rejected parts on a reference instrument.",
    "Environment": "Overlay the defect rate with temperature and humidity logs and check the controlled range for the process.",
    "Manpower": "Compare defect rates by operator tenure, review training records and observe the step on each shift.",
}
WHY_DIM = {"line": "line", "shift": "shift", "product": "product", "supplier": "supplier"}


@dataclass
class Investigation:
    code: str
    name: str
    category: str
    category_share: float
    events: int
    cost: float
    cost_share: float
    scope: dict
    focus: dict | None
    hotspots: pd.DataFrame
    top: dict
    weeks: pd.DatetimeIndex
    counts: np.ndarray
    expo: np.ndarray
    segs: pd.DataFrame
    changes: list = field(default_factory=list)
    env: dict | None = None
    whys: list = field(default_factory=list)
    hypothesis: str = ""
    verify: str = ""
    status: str = ""


def where_text(f: dict) -> str:
    parts = []
    for k, v in f.items():
        parts.append({"line": f"line {v}", "shift": f"the {v} shift", "supplier": f"parts from {v}",
                      "product": f"{v}"}.get(k, f"{k} {v}"))
    return ", ".join(parts)


def _focus(segs: pd.DataFrame, weeks: pd.DatetimeIndex) -> tuple[list, float] | None:
    """Weeks where the issue ran well above its own baseline."""
    if len(segs) < 2:
        return None
    long = segs[segs.weeks >= 6]
    base = (long if len(long) else segs).rate.min()
    hot = segs[segs.rate >= 2.0 * max(base, 1e-9)]
    if hot.empty or hot.weeks.sum() > 0.7 * len(weeks):
        return None
    wk = []
    for r in hot.itertuples():
        wk += list(pd.date_range(r.start, r.end, freq="W-MON"))
    return wk, float(base)


def investigate(ds: Dataset, ev: pd.DataFrame, code: str, name: str, category: pd.Series,
                total_cost: float) -> Investigation:
    g = ev[ev.code == code]
    cat_vc = category.loc[g.index].value_counts(normalize=True)
    # 1) when: change points on the whole issue
    w, c, e = A.series(ds, g, {})
    segs0 = A.segments(w, c, e, A.changepoints(c, e))
    foc = _focus(segs0, w)
    focus_scope = {"weeks": foc[0]} if foc else {}
    gf = g[g.week.isin(foc[0])] if foc else g
    # 2) what: structural product scope (only certain products can have it)
    pscope = A.product_scope(ds, g)
    scope = {"product": pscope} if pscope else {}
    # 3) where: hotspots, preferring the focus window when there is one
    hs_all = A.hotspots(ds, g, scope)
    hs_foc = A.hotspots(ds, g, {**scope, **focus_scope}) if foc else pd.DataFrame()
    hs = hs_foc if (len(hs_foc) and (hs_all.empty or hs_foc.score.iloc[0] >= hs_all.score.iloc[0])) else hs_all
    top = {}
    if len(hs):
        best = hs.iloc[0]
        if best.order == 2:  # prefer the simpler explanation when it does nearly as well
            parents = hs[(hs.order == 1) & hs.filters.map(lambda f: set(f.items()) <= set(best.filters.items()))]
            if len(parents):
                par = parents.loc[parents.events.idxmax()]
                sharper = best.rate_ratio >= 1.5 * par.rate_ratio and best.events >= 0.85 * par.events
                if not sharper:
                    best = par
        top = dict(best.filters)
        hs = pd.concat([hs.loc[[best.name]], hs.drop(index=best.name)]).reset_index(drop=True)
    # 4) when, again, inside the hotspot (cleaner signal)
    w, c, e = A.series(ds, g, {**scope, **top})
    cps = A.changepoints(c, e)
    segs = A.segments(w, c, e, cps)
    changes = []
    for i in cps:
        before = per10k(c[max(0, i - 8):i].sum(), e[max(0, i - 8):i].sum())
        after = per10k(c[i:i + 8].sum(), e[i:i + 8].sum())
        direction = "up" if after > before else "down"
        item = dict(week=w[i], before=before, after=after, direction=direction, match=None, capa=None)
        if direction == "up":
            m = A.match_changes(ds, w[i], {**top, **({"product": pscope[0]} if len(pscope) == 1 else {})})
            if len(m) and m.iloc[0].score > 0:
                item["match"] = m.iloc[0].to_dict()
        elif ds.capa is not None and "implemented" in ds.capa:
            near = ds.capa[(ds.capa.implemented >= w[i] - pd.Timedelta(weeks=4)) & (ds.capa.implemented <= w[i] + pd.Timedelta(weeks=1))]
            if len(near):
                item["capa"] = near.iloc[0].capa_id
        changes.append(item)
    env = A.environment_link(ds, *A.series(ds, g, scope))
    inv = Investigation(code=code, name=name, category=cat_vc.index[0], category_share=float(cat_vc.iat[0]),
                        events=len(g), cost=float(g.cost_usd.sum()), cost_share=float(g.cost_usd.sum() / total_cost),
                        scope=scope, focus=({"start": min(foc[0]), "end": max(foc[0]), "baseline": foc[1]} if foc else None),
                        hotspots=hs, top=top, weeks=w, counts=c, expo=e, segs=segs, changes=changes, env=env)
    five_whys(inv, g)
    return inv


def five_whys(inv: Investigation, g: pd.DataFrame) -> None:
    W = []
    src = g.source.value_counts() if "source" in g else pd.Series(dtype=int)
    cust = int(src.get("Customer complaint", 0) + src.get("Return (RMA)", 0))
    W.append(dict(q="What is the problem?",
                  a=f"{inv.name}: {inv.events:,} events costing ${inv.cost:,.0f} ({inv.cost_share:.0%} of quality cost)"
                    + (f", {cust:,} of them reached customers." if cust else "."),
                  evidence="Pareto of corrected defect codes"))
    if inv.top:
        h = inv.hotspots.iloc[0]
        where = where_text(inv.top); where = where[0].upper() + where[1:]
        scope_txt = f" among {', '.join(inv.scope['product'])}" if inv.scope.get("product") else ""
        W.append(dict(q="Where is it concentrated?",
                      a=f"{where}{scope_txt}: {h.events} events, {h.rate_ratio:.1f}x the rate expected from units built there.",
                      evidence=f"Exposure-adjusted hotspot test, q = {h.q:.1e}"))
    elif inv.scope.get("product"):
        W.append(dict(q="Where is it concentrated?",
                      a=f"Only on {', '.join(inv.scope['product'])}; no line, shift or supplier stands out within them.",
                      evidence="Exposure-adjusted hotspot test"))
    else:
        W.append(dict(q="Where is it concentrated?", a="Spread evenly across lines, shifts, products and suppliers.",
                      evidence="No significant hotspot (q > 0.01)"))
    ups = [c for c in inv.changes if c["direction"] == "up"]
    if inv.env:
        en = inv.env
        W.append(dict(q="When does it happen?",
                      a=f"It tracks {en['variable'].replace('_pct', '').replace('_f', '')}: {en['rate_high']:.0f} per 10k units in the most humid quarter of weeks vs {en['rate_low']:.0f} in the driest (Spearman {en['rho']:.2f}).",
                      evidence=f"Weekly rate vs environment log, p = {en['p']:.1e}"))
    elif ups:
        u = max(ups, key=lambda x: x["after"] - x["before"])
        W.append(dict(q="When did it start?",
                      a=f"Week of {u['week']:%b %d, %Y}: rate jumped from {u['before']:.0f} to {u['after']:.0f} per 10k units.",
                      evidence="Poisson change-point detection on the hotspot"))
    else:
        W.append(dict(q="When does it happen?", a="Steady over the whole period; no step change.",
                      evidence="No change point above the penalty"))
    matched = sorted([c for c in ups if c["match"]], key=lambda x: x["before"] - x["after"])
    if matched:
        m = matched[0]["match"]
        W.append(dict(q="What changed?",
                      a=f"{m['description']} ({m['type']}, {pd.Timestamp(m['date']):%b %d})" + (
                          ", the same week as the jump." if abs(m['weeks_before']) < 0.5 else
                          f", {abs(m['weeks_before']):.0f} week{'s' if abs(m['weeks_before']) >= 1.5 else ''} "
                          + ("before" if m['weeks_before'] > 0 else "after") + " the jump."),
                      evidence="Change-point aligned with management-of-change log"))
    elif inv.env:
        W.append(dict(q="What changed?", a="Seasonal conditions, not a single event: the rate rises whenever the environment does.",
                      evidence="Environment correlation"))
    else:
        W.append(dict(q="What changed?", a="Nothing in the change log lines up; collect more context from the floor.",
                      evidence="No matching change"))
    W.append(dict(q="Why did that cause it? (root-cause category)",
                  a=f"{inv.category}: {inv.category_share:.0%} of these events are classified {inv.category.lower()} from their descriptions.",
                  evidence="6M text classifier"))
    inv.whys = W
    inv.verify = VERIFY.get(inv.category, "")
    if matched:
        m = matched[0]["match"]
        inv.hypothesis = (f"{inv.name}" + (f" on {where_text(inv.top)}" if inv.top else "")
                          + f" started right after this change: {m['description'].rstrip('.')}.")
    elif inv.env:
        inv.hypothesis = (f"{inv.name} rise and fall with {inv.env['variable'].split('_')[0]}"
                          + (f" on {', '.join(inv.scope['product'])}" if inv.scope.get('product') else "")
                          + ". The process is not protected from the environment.")
    elif inv.top:
        inv.hypothesis = f"Something specific to {where_text(inv.top)} is causing {inv.name.lower()}."
    else:
        inv.hypothesis = "A chronic, system-wide problem rather than a special cause: improve the general process, not one line or supplier."
