"""Run the whole root cause analysis and return one result object."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from .classify import ClassifierResult, classify
from .data import CATEGORIES, Dataset, load, per10k
from .issues import IssueResult, discover
from .rca import Investigation, investigate


@dataclass
class Result:
    ds: Dataset
    events: pd.DataFrame
    issues: IssueResult
    clf: ClassifierResult
    pareto: pd.DataFrame
    pareto_dims: dict
    investigations: list[Investigation]
    capa: pd.DataFrame
    fishbone: pd.DataFrame
    summary: dict
    benchmark: dict | None = None
    runtime: float = 0.0
    notes: list = field(default_factory=list)


def _status(inv: Investigation, capa: pd.DataFrame) -> str:
    rec = capa[(capa.issue == inv.code) & (capa.verdict == "Recurred")] if len(capa) else capa
    if len(rec):
        return "Recurred"
    if inv.env:
        return "Seasonal"
    if len(inv.segs) > 1:
        base = inv.segs[inv.segs.weeks >= 6].rate.min() if (inv.segs.weeks >= 6).any() else inv.segs.rate.min()
        last = inv.segs.rate.iloc[-1]
        if last >= 2 * max(base, 1e-9):
            return "Active"
        if inv.segs.rate.max() >= 2 * max(base, 1e-9):
            return "Contained"
    return "Chronic" if not inv.top else "Hotspot"


def _excess_cost(inv: Investigation, g: pd.DataFrame) -> float:
    """Cost above the issue's own baseline inside the hotspot: what fixing the special cause is worth."""
    c, e = inv.counts, inv.expo
    avg = g.cost_usd.mean() if len(g) else 0.0
    if inv.env:
        rate = np.where(e > 0, c / np.maximum(e, 1), 0)
        base = inv.env["rate_low"] / 1e4
        return float(np.clip(c - base * e, 0, None).sum() * avg)
    if len(inv.segs) > 1:
        long = inv.segs[inv.segs.weeks >= 6]
        base = (long if len(long) else inv.segs).rate.min() / 1e4
        return float(np.clip(c - base * e, 0, None).sum() * avg)
    if inv.top and len(inv.hotspots):
        h = inv.hotspots.iloc[0]
        return float(max(0.0, h.events - h.expected) * avg)
    return 0.0


def run(events: Path, production: Path | None = None, capa: Path | None = None, change_log: Path | None = None,
        environment: Path | None = None, truth: Path | None = None, causes: Path | None = None) -> Result:
    t0 = time.time()
    ds = load(events, production, capa, change_log, environment)
    issues = discover(ds.events)
    ev = ds.events.assign(code=issues.code, original_code=ds.events.defect_code)
    clf = classify(ev)
    ev["category"] = clf.category
    ev["category_confidence"] = clf.confidence
    ev["needs_review"] = clf.needs_review
    ev["issue"] = ev.code.map(issues.names)
    total = float(ev.cost_usd.sum())

    par = A.pareto(ev, "code")
    par["issue"] = par.code.map(issues.names)
    raw = A.pareto(ev.assign(c=ev.original_code.replace("", "UNCODED")), "c")
    pdims = {d: A.pareto(ev, d) for d in ds.dims}

    invs = [investigate(ds, ev, c, issues.names[c], clf.category, total) for c in par.code]
    linked = A.capa_scope(ev, issues.code, ds.dims)
    by_code = {c: g for c, g in ev.groupby("code")}
    cap = A.capa_effectiveness(ds, by_code, linked)
    if len(cap):
        cap["issue_name"] = cap.issue.map(issues.names)
    for inv in invs:
        inv.status = _status(inv, cap)
        inv.excess_cost = _excess_cost(inv, by_code[inv.code])
        has = cap[cap.issue == inv.code] if len(cap) else pd.DataFrame()
        inv.capa = has.to_dict("records")
        inv.needs_capa = inv.status in ("Active", "Recurred", "Seasonal") and not (
            len(has) and (has.verdict == "Effective").any() and inv.status != "Recurred")

    fb = []
    for cat in CATEGORIES:
        g = ev[ev.category == cat]
        top = g.groupby("issue").cost_usd.sum().sort_values(ascending=False)
        top = top[top >= 0.15 * top.sum()].head(3)
        fb.append(dict(category=cat, events=len(g), cost=float(g.cost_usd.sum()),
                       share=float(g.cost_usd.sum() / total), top=list(top.index)))
    fishbone = pd.DataFrame(fb)

    special = [i for i in invs if i.status != "Chronic" and getattr(i, "excess_cost", 0) > 0.01 * total]
    summary = dict(
        events=len(ev), cost=total, start=ev.date.min(), end=ev.date.max(),
        units=float(ds.production.units.sum()) if ds.production is not None else np.nan,
        issues=len(par), vital_few=int(par.vital_few.sum()),
        recoded=int(issues.recoded.sum()), recode_rate=issues.recode_rate,
        raw_top=raw.c.iloc[0], raw_top_share=float(raw.share.iloc[0]),
        tagged=clf.n_train, auto_tagged=int((ev.qa_category == "").sum()), review=int(clf.needs_review.sum()),
        cv_accuracy=clf.cv_accuracy,
        special=len(special), special_cost=float(sum(i.excess_cost for i in special)),
        needs_capa=[i.name for i in invs if i.needs_capa],
        capa_total=len(cap), capa_effective=int((cap.verdict == "Effective").sum()) if len(cap) else 0,
        recurred=[r.capa_id for r in cap.itertuples() if r.verdict == "Recurred"] if len(cap) else [],
    )
    res = Result(ds=ds, events=ev, issues=issues, clf=clf, pareto=par, pareto_dims=pdims, investigations=invs,
                 capa=cap, fishbone=fishbone, summary=summary, notes=ds.notes)
    if truth is not None and Path(truth).exists():
        res.benchmark = benchmark(res, Path(truth), Path(causes) if causes else None)
    res.runtime = time.time() - t0
    return res


def benchmark(res: Result, truth: Path, causes: Path | None) -> dict:
    tr = pd.read_csv(truth).set_index("event_id").loc[res.events.event_id]
    code_map = {"crack": "DIM-CRK", "fastener": "ASM-TRQ", "label": "LBL-ERR", "adhesive": "BND-FAIL",
                "falsereject": "DIM-OOT", "oring": "ASM-MISS", "scratch": "COS-SCR", "shipdamage": "PKG-DMG",
                "electrical": "ELE-FAIL", "wrongpart": "ASM-WRONG"}
    true_code = tr.family.map(code_map).to_numpy()
    ev = res.events
    untagged = (ev.qa_category == "").to_numpy()
    out = dict(
        raw_code_acc=float((ev.original_code.to_numpy() == true_code).mean()),
        fixed_code_acc=float((ev.code.to_numpy() == true_code).mean()),
        cat_acc=float((ev.category.to_numpy()[untagged] == tr.true_category.to_numpy()[untagged]).mean()),
        kw_acc=float(res.clf.keyword_agreement), rows=[],
    )
    from .classify import keyword_baseline
    kw = keyword_baseline(ev.text).to_numpy()
    out["kw_acc"] = float((kw[untagged] == tr.true_category.to_numpy()[untagged]).mean())
    if causes is None or not causes.exists():
        return out
    cz = pd.read_csv(causes).fillna("")
    inv_by = {i.code: i for i in res.investigations}
    for c in cz.itertuples():
        inv = inv_by.get(c.defect_code)
        checks = {}
        checks["issue"] = inv is not None and inv in res.investigations[: res.summary["vital_few"] + 3]
        checks["category"] = inv is not None and inv.category == c.category
        scope = A._scope_of(c.scope)
        if inv is None:
            checks["where"] = False
        elif not scope:
            checks["where"] = not inv.top
        else:
            checks["where"] = all(str(inv.top.get(k)) == v for k, v in scope.items()) or (
                c.start == "seasonal" and bool(inv.scope.get("product")))
        if c.start == "seasonal":
            checks["when"] = inv is not None and inv.env is not None
        else:
            st = pd.Timestamp(c.start)
            ups = [x for x in (inv.changes if inv else []) if x["direction"] == "up"]
            checks["when"] = any(abs((x["week"] - st).days) <= 14 for x in ups)
        why = inv.whys[3]["a"] if inv else ""
        checks["what_changed"] = inv is not None and ("Seasonal" in why or any(
            x.get("match") for x in inv.changes if x["direction"] == "up" and abs((x["week"] - (pd.Timestamp(c.start) if c.start != "seasonal" else x["week"])).days) <= 14))
        if c.capa_id:
            row = res.capa[res.capa.capa_id == c.capa_id]
            checks["capa"] = len(row) and row.verdict.iat[0] == c.expected_capa_verdict
            verdict = row.verdict.iat[0] if len(row) else "-"
        else:
            checks["capa"] = None
            verdict = "-"
        out["rows"].append(dict(cause_id=c.cause_id, cause=c.cause, category=c.category, scope=c.scope,
                                start=c.start, capa=c.capa_id, expected=c.expected_capa_verdict, got=verdict,
                                found=inv.name if inv else "-", got_where=", ".join(f"{k}={v}" for k, v in (inv.top if inv else {}).items()) or ("products: " + ", ".join(inv.scope.get("product", [])) if inv and inv.scope.get("product") else "-"),
                                checks=checks))
    tot = sum(1 for r in out["rows"] for v in r["checks"].values() if v is not None)
    ok = sum(1 for r in out["rows"] for v in r["checks"].values() if v)
    out["checks_passed"], out["checks_total"] = ok, tot
    out["causes_fully_found"] = sum(all(v for v in r["checks"].values() if v is not None) for r in out["rows"])
    return out
