"""Loading, validation and exposure (units built) for quality-event data."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["Materials", "Machines", "Methods", "Measurement", "Environment", "Manpower"]
DIMENSIONS = ["line", "shift", "product", "supplier"]

ALIASES = {
    "event_id": ["event_id", "id", "ncr", "ncr_id", "complaint_id", "record_id"],
    "date": ["date", "event_date", "opened", "created", "date_opened"],
    "description": ["description", "desc", "issue", "problem", "details", "summary"],
    "defect_code": ["defect_code", "code", "failure_code", "defect"],
    "cost_usd": ["cost_usd", "cost", "cost_of_quality", "amount"],
    "units_affected": ["units_affected", "qty", "quantity", "units"],
    "qa_category": ["qa_category", "category", "6m", "cause_category"],
}


@dataclass
class Dataset:
    events: pd.DataFrame
    production: pd.DataFrame | None = None
    capa: pd.DataFrame | None = None
    change_log: pd.DataFrame | None = None
    environment: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def dims(self) -> list[str]:
        return [d for d in DIMENSIONS if d in self.events.columns]


def _rename(df: pd.DataFrame, aliases: bool = True) -> pd.DataFrame:
    lower = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=lower)
    if not aliases:
        return df
    for canon, names in ALIASES.items():
        if canon not in df.columns:
            for n in names:
                if n in df.columns:
                    df = df.rename(columns={n: canon})
                    break
    return df


def week_of(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s)
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()


def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b[a-z]{3}-\d{4}-\d+\b", " ", s)          # lot numbers
    s = re.sub(r"\b\d+(\.\d+)?\s*(nm|mm|in|%)?\b", " ", s)  # numbers and units
    s = re.sub(r"[^a-z\- ]", " ", s)
    s = s.replace("o-ring", "oring").replace("re-measure", "remeasure").replace("re-inspection", "reinspection")
    return re.sub(r"\s+", " ", s).strip()


def load(events: Path, production: Path | None = None, capa: Path | None = None,
         change_log: Path | None = None, environment: Path | None = None) -> Dataset:
    ev = _rename(pd.read_csv(events))
    notes = []
    for col in ("event_id", "date", "description"):
        if col not in ev.columns:
            raise ValueError(f"events file needs a '{col}' column (found: {', '.join(ev.columns)})")
    ev["date"] = pd.to_datetime(ev["date"], errors="coerce")
    bad = ev["date"].isna().sum()
    if bad:
        notes.append(f"Dropped {bad} events with unreadable dates.")
        ev = ev.dropna(subset=["date"])
    dup = ev.duplicated("event_id").sum()
    if dup:
        notes.append(f"Removed {dup} duplicate event IDs.")
        ev = ev.drop_duplicates("event_id")
    ev["description"] = ev["description"].fillna("").astype(str)
    ev["text"] = ev["description"].map(clean_text)
    if "cost_usd" not in ev.columns:
        ev["cost_usd"] = 1.0
        notes.append("No cost column: Pareto ranks by event count.")
    ev["cost_usd"] = pd.to_numeric(ev["cost_usd"], errors="coerce").fillna(0.0)
    for c in ("defect_code", "qa_category", "capa_id"):
        if c not in ev.columns:
            ev[c] = ""
        ev[c] = ev[c].fillna("").astype(str)
    ev["qa_category"] = ev["qa_category"].str.strip().str.title()
    ev.loc[~ev.qa_category.isin(CATEGORIES), "qa_category"] = ""
    ev["week"] = week_of(ev["date"])
    ev = ev.sort_values("date").reset_index(drop=True)

    ds = Dataset(events=ev, notes=notes)
    if production is not None and Path(production).exists():
        p = _rename(pd.read_csv(production), aliases=False)
        p["week"] = week_of(p["week"] if "week" in p else p["date"])
        ds.production = p
    else:
        ds.notes.append("No production file: rates use event counts only (no exposure).")
    if capa is not None and Path(capa).exists():
        c = _rename(pd.read_csv(capa), aliases=False)
        for col in ("opened", "implemented"):
            if col in c:
                c[col] = pd.to_datetime(c[col])
        ds.capa = c
    if change_log is not None and Path(change_log).exists():
        cl = _rename(pd.read_csv(change_log), aliases=False)
        cl["date"] = pd.to_datetime(cl["date"])
        ds.change_log = cl
    if environment is not None and Path(environment).exists():
        en = _rename(pd.read_csv(environment), aliases=False)
        en["week"] = week_of(en["week"] if "week" in en else en["date"])
        ds.environment = en
    return ds


def weekly_exposure(ds: Dataset, mask: dict | None = None) -> pd.Series:
    """Units built per week, optionally filtered to {dim: value}. Falls back to ones."""
    weeks = pd.date_range(ds.events.week.min(), ds.events.week.max(), freq="W-MON")
    if ds.production is None:
        return pd.Series(1.0, index=weeks)
    p = ds.production
    if mask:
        for k, v in mask.items():
            if k in p.columns:
                p = p[p[k] == v]
    s = p.groupby("week")["units"].sum().reindex(weeks).fillna(0.0)
    return s


def exposure_share(ds: Dataset, dim: str) -> pd.Series | None:
    if ds.production is None or dim not in ds.production.columns:
        return None
    s = ds.production.groupby(dim)["units"].sum()
    return s / s.sum()


def weekly_counts(ev: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.Series:
    return ev.groupby("week").size().reindex(weeks).fillna(0).astype(float)


def per10k(count: float, units: float) -> float:
    return float(count) / units * 1e4 if units > 0 else np.nan
