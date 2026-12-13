import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from faultline import analysis as A
from faultline.engine import run
from faultline.report import render_html, write_excel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sample_data"


@pytest.fixture(scope="session")
def res():
    if not (DATA / "quality_events.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_sample_data.py"), "--out", str(DATA)], check=True)
    return run(DATA / "quality_events.csv", DATA / "production.csv", DATA / "capa.csv", DATA / "change_log.csv",
               DATA / "environment.csv", DATA / "ground_truth.csv", DATA / "ground_truth_causes.csv")


def test_code_correction_beats_raw_codes(res):
    b = res.benchmark
    assert b["raw_code_acc"] < 0.8
    assert b["fixed_code_acc"] > 0.95


def test_6m_classifier_beats_keywords(res):
    b = res.benchmark
    assert b["cat_acc"] > 0.9
    assert b["cat_acc"] > b["kw_acc"] + 0.1


def test_pareto_is_consistent(res):
    p = res.pareto
    assert abs(p.cost.sum() - res.events.cost_usd.sum()) < 1e-6
    assert p.cum_share.is_monotonic_increasing and abs(p.cum_share.iloc[-1] - 1) < 1e-9
    assert p.vital_few.iloc[0]


def test_all_planted_causes_found(res):
    b = res.benchmark
    assert b["causes_fully_found"] == len(b["rows"]) == 6
    assert b["checks_passed"] == b["checks_total"]


def test_capa_verdicts(res):
    v = dict(zip(res.capa.capa_id, res.capa.verdict))
    assert v["CAPA-0128"] == "Recurred"
    assert v["CAPA-0156"] == "Partial"
    assert v["CAPA-0141"] == v["CAPA-0163"] == "Effective"


def test_changepoints_find_a_clean_step():
    rng = np.random.default_rng(1)
    expo = np.full(60, 1000.0)
    counts = np.r_[rng.poisson(2, 30), rng.poisson(12, 30)].astype(float)
    assert A.changepoints(counts, expo) == [30]
    flat = rng.poisson(5, 60).astype(float)
    assert A.changepoints(flat, expo) == []


def test_rate_ratio_interval_covers_truth():
    rr, lo, hi, p = A.rate_ratio_ci(100, 1e5, 50, 1e5)
    assert lo < 0.5 < hi and abs(rr - 0.5) < 1e-9 and p < 1e-3


def test_hotspot_adjusts_for_product_mix(res):
    # adhesive failures live only on sensor products; L2 builds them, but L2 must not be blamed for that
    inv = next(i for i in res.investigations if i.code == "BND-FAIL")
    assert inv.scope.get("product") and "line" not in inv.top
    assert inv.env is not None and inv.env["variable"] == "humidity_pct"


def test_minimal_input_works(tmp_path, res):
    ev = res.events[["event_id", "date", "description", "defect_code"]].copy()
    f = tmp_path / "ev.csv"
    ev.to_csv(f, index=False)
    r = run(f)
    assert r.summary["events"] == len(ev) and len(r.pareto) > 3
    assert any("No cost column" in n for n in r.notes)


def test_outputs(res, tmp_path):
    html = render_html(res, tmp_path / "r.html")
    text = html.read_text()
    assert "Root Cause Analysis" in text and "__DATA__" not in text
    xlsx = write_excel(res, tmp_path / "r.xlsx")
    sheets = pd.ExcelFile(xlsx).sheet_names
    assert {"Summary", "Pareto", "Root causes", "CAPA effectiveness", "Events"} <= set(sheets)
