"""Generate a realistic quality-event dataset for a fictional component manufacturer.

Six root causes are planted, one per 6M category, each with its own location, start
date and (sometimes) a corrective action. Operators mis-code about a quarter of defect
codes and QA has tagged only ~30% of events with a 6M category, which is what makes
automated root cause analysis necessary. A hidden truth file records the real cause of
every event so the engine can be scored.

Outputs (sample_data/):
  quality_events.csv   one row per complaint, NCR, return or audit finding
  production.csv       units built per week x line x shift x product x supplier
  capa.csv             corrective actions with implementation dates
  change_log.csv       management-of-change log (supplier lots, SOP revs, hires, calibration)
  environment.csv      weekly plant humidity and temperature
  ground_truth.csv     true cause of every event (for benchmarking only)
  ground_truth_causes.csv  the six planted causes and what a good RCA should conclude
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)

START, END = pd.Timestamp("2025-07-07"), pd.Timestamp("2026-11-30")
WEEKS = pd.date_range(START, END, freq="W-MON")
LINES = ["L1", "L2", "L3", "L4"]
SHIFTS = ["Day", "Swing", "Night"]
PRODUCTS = {  # product -> (name, suppliers, unit cost, lines)
    "P-100": ("Pump housing", ["Brightline Polymers", "Apex Resins"], 38.0, ["L1", "L3"]),
    "P-140": ("Pump housing XL", ["Brightline Polymers", "Apex Resins"], 52.0, ["L3"]),
    "V-220": ("Valve assembly", ["Corvel Metals"], 74.0, ["L1", "L4"]),
    "V-260": ("Check valve", ["Corvel Metals"], 41.0, ["L4"]),
    "S-310": ("Sensor module", ["Delmar Electronics"], 118.0, ["L2"]),
    "S-350": ("Sensor module Pro", ["Delmar Electronics"], 164.0, ["L2"]),
}
SHIFT_SHARE = {"Day": 0.45, "Swing": 0.35, "Night": 0.20}
SCALE = 6.0  # overall event intensity
SOURCES = ["NCR", "Customer complaint", "Return (RMA)", "Audit finding"]

# --- description templates -------------------------------------------------------
T = {
    "crack": [
        "Hairline crack on {name} near inlet boss",
        "Housing cracked after torque-down, material looks brittle at gate",
        "Customer reports cracked housing, leak at port",
        "Split housing found at incoming inspection, resin appears brittle",
        "Crack propagating from mounting ear on {name}",
        "Brittle fracture on housing during pressure test",
        "{name} cracked at weld line, lot {lot}",
        "Leak at port - crack visible under magnification",
    ],
    "fastener": [
        "Fastener backed out during vibration test",
        "Cover screw torque measured 1.6 Nm, spec 2.2 Nm",
        "Customer reports rattle, cover screws loose",
        "Loose screws on {name} at final inspection",
        "Torque audit: 4 of 10 screws under spec",
        "Unit came apart in field, fasteners not tight",
        "Screw backed out after thermal cycle",
        "Low torque on mounting screws, driver reading normal",
    ],
    "label": [
        "Label shows wrong UDI for {name}",
        "Lot number on label does not match traveler",
        "Wrong revision printed on product label",
        "Barcode scans to different part number",
        "Customer received {name} with mislabeled carton",
        "Label template missing expiry field",
        "Label printed per new SOP shows incorrect date format",
        "Part label and box label disagree",
    ],
    "adhesive": [
        "Bond line separation on sensor cap",
        "Adhesive did not fully cure, cap lifted",
        "Delamination of bonded window on {name}",
        "Cap pulled off at low force, tacky adhesive",
        "Moisture under bonded lens, adhesive failure",
        "Potting compound soft after cure cycle",
        "Customer reports cap separation after 2 weeks",
        "Bond strength test failed, adhesive voids",
    ],
    "falsereject": [
        "CMM reports bore out of tolerance, re-measure on bench in tolerance",
        "Dimensional reject at gauge G-07, re-inspection passed",
        "OOT on flatness per CMM, part good on surface plate",
        "Gauge flagged diameter high, manual check within spec",
        "Batch held for dimensional OOT, 0 confirmed after re-measure",
        "Measurement disagreement between CMM and height gauge",
        "Inspection reject, measurement repeatability poor",
    ],
    "oring": [
        "O-ring missing from {name}",
        "Missing seal found at final leak test",
        "Operator skipped step 4, o-ring not installed",
        "Leak at final test, seal not seated",
        "Seal pinched during assembly by operator",
        "Customer reports leak, o-ring absent",
        "Assembly step missed, gasket not installed",
    ],
    # background noise
    "scratch": [
        "Cosmetic scratch on {name} surface",
        "Scuff marks from handling at packout",
        "Customer reports scratched finish",
        "Surface blemish, dropped at packing station",
    ],
    "shipdamage": [
        "Carton crushed in transit, {name} damaged",
        "Shipping damage reported by customer",
        "Box wet on arrival, units damaged",
    ],
    "electrical": [
        "Sensor output out of range at functional test",
        "Intermittent signal on {name}, component failure",
        "Connector pin bent from supplier",
        "Capacitor failure on PCB, supplier component",
    ],
    "wrongpart": [
        "Wrong part picked for kit",
        "Kit contained wrong valve seat",
        "Incorrect component installed per work instruction",
    ],
}
CAT = {  # family -> true 6M category
    "crack": "Materials", "fastener": "Machines", "label": "Methods", "adhesive": "Environment",
    "falsereject": "Measurement", "oring": "Manpower", "scratch": "Methods",
    "shipdamage": "Environment", "electrical": "Materials", "wrongpart": "Methods",
}
CODE = {  # family -> the defect code a careful QA engineer would choose
    "crack": "DIM-CRK", "fastener": "ASM-TRQ", "label": "LBL-ERR", "adhesive": "BND-FAIL",
    "falsereject": "DIM-OOT", "oring": "ASM-MISS", "scratch": "COS-SCR",
    "shipdamage": "PKG-DMG", "electrical": "ELE-FAIL", "wrongpart": "ASM-WRONG",
}
ALL_CODES = sorted(set(CODE.values()))
BASE = {  # background events per 10,000 units
    "crack": 0.9, "fastener": 0.8, "label": 0.6, "adhesive": 0.0, "falsereject": 0.5,
    "oring": 0.7, "scratch": 1.6, "shipdamage": 0.8, "electrical": 0.0, "wrongpart": 0.5,
}
SENSOR_BASE = {"adhesive": 1.4, "electrical": 1.8}  # sensor-only families


def humidity(week: pd.Timestamp) -> float:
    doy = week.dayofyear
    return 48 + 22 * np.exp(-((doy - 205) / 42) ** 2) + RNG.normal(0, 3)


def build_production() -> pd.DataFrame:
    rows = []
    for w in WEEKS:
        for p, (_, sups, _, lines) in PRODUCTS.items():
            weekly = {"P-100": 2600, "P-140": 900, "V-220": 1800, "V-260": 1400,
                      "S-310": 1500, "S-350": 700}[p] * RNG.uniform(0.88, 1.12)
            for line in lines:
                for sh in SHIFTS:
                    units = weekly / len(lines) * SHIFT_SHARE[sh]
                    if len(sups) == 1:
                        split = {sups[0]: 1.0}
                    else:  # Brightline is the primary resin supplier
                        split = {sups[0]: 0.6, sups[1]: 0.4}
                    for s, f in split.items():
                        rows.append((w, line, sh, p, s, int(round(units * f))))
    return pd.DataFrame(rows, columns=["week", "line", "shift", "product", "supplier", "units"])


def planted_multiplier(fam, w, r, hum):
    """Extra events per 10k units for the planted causes. Returns (rate, cause_id)."""
    line, sh, p, s = r.line, r.shift, r.product, r.supplier
    if fam == "crack" and s == "Brightline Polymers" and p in ("P-100", "P-140"):
        if pd.Timestamp("2026-02-09") <= w < pd.Timestamp("2026-04-27"):
            return 9.0, "RC1"
    if fam == "fastener" and line == "L3" and sh == "Night":
        if pd.Timestamp("2025-11-03") <= w < pd.Timestamp("2026-01-19"):
            return 26.0, "RC2"
        if w >= pd.Timestamp("2026-06-15"):  # recurrence: PM interval never changed
            return 22.0, "RC2"
    if fam == "label" and w >= pd.Timestamp("2026-05-04"):
        boost = 5.5 if w < pd.Timestamp("2026-07-20") else 2.4  # CAPA only half-works
        return boost, "RC3"
    if fam == "adhesive" and line == "L2":
        extra = max(0.0, (hum - 55) * 0.55)
        if extra > 0:
            return extra, "RC4"
    if fam == "falsereject" and line == "L1":
        if pd.Timestamp("2026-08-03") <= w < pd.Timestamp("2026-10-05"):
            return 9.0, "RC5"
    if fam == "oring" and sh == "Swing" and p.startswith("V"):
        if pd.Timestamp("2026-03-02") <= w < pd.Timestamp("2026-05-25"):
            weeks_in = (w - pd.Timestamp("2026-03-02")).days / 7
            return 16.0 * np.exp(-weeks_in / 6), "RC6"
    return 0.0, None


def miscode(code: str) -> str:
    if RNG.random() < 0.26:
        confusers = {"DIM-CRK": ["DIM-OOT", "COS-SCR"], "ASM-TRQ": ["ASM-MISS", "ASM-WRONG"],
                     "LBL-ERR": ["ASM-WRONG", "PKG-DMG"], "BND-FAIL": ["ELE-FAIL", "ASM-MISS"],
                     "DIM-OOT": ["DIM-CRK", "ASM-WRONG"], "ASM-MISS": ["ASM-TRQ", "ASM-WRONG"]}
        return RNG.choice(confusers.get(code, ALL_CODES))
    return code


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    prod = build_production()
    env = pd.DataFrame({"week": WEEKS, "humidity_pct": [round(humidity(w), 1) for w in WEEKS]})
    env["temp_f"] = (62 + 0.45 * (env.humidity_pct - 48) + RNG.normal(0, 2, len(env))).round(1)
    hum = dict(zip(env.week, env.humidity_pct))

    events, truth = [], []
    eid = 10000
    for r in prod.itertuples(index=False):
        sensor = r.product.startswith("S")
        for fam in T:
            base = SENSOR_BASE.get(fam, 0.0) if fam in SENSOR_BASE else BASE[fam]
            if fam in ("adhesive", "electrical") and not sensor:
                continue
            if fam in ("crack",) and not r.product.startswith("P"):
                base *= 0.3
            extra, cause = planted_multiplier(fam, r.week, r, hum[r.week])
            lam_base = SCALE * base * r.units / 1e4
            lam_extra = SCALE * extra * r.units / 1e4
            nb, ne = RNG.poisson(lam_base), RNG.poisson(lam_extra)
            for k in range(nb + ne):
                is_planted = k >= nb
                eid += 1
                day = r.week + pd.Timedelta(days=int(RNG.integers(0, 7)))
                name = PRODUCTS[r.product][0].lower()
                lot = f"{r.supplier.split()[0][:3].upper()}-{day:%y%m}-{RNG.integers(10, 99)}"
                desc = RNG.choice(T[fam]).format(name=name, lot=lot)
                if RNG.random() < 0.15:
                    desc = desc.lower()
                if RNG.random() < 0.10:
                    desc += RNG.choice([". Containment started.", ". Units quarantined.",
                                        ". See attached photos.", ". 2nd occurrence this month."])
                src = RNG.choice(SOURCES, p=[0.52, 0.24, 0.18, 0.06])
                if fam == "falsereject":
                    src = "NCR"
                units_aff = int(max(1, RNG.gamma(1.4, 6 if src == "NCR" else 2)))
                unit_cost = PRODUCTS[r.product][2]
                handling = {"NCR": 85, "Customer complaint": 420, "Return (RMA)": 260,
                            "Audit finding": 600}[src]
                cost = units_aff * unit_cost * (0.25 if fam == "falsereject" else 1.0) + handling
                true_cat = CAT[fam]
                qa_cat = ""
                if RNG.random() < 0.30:  # QA tagged ~30%, with some disagreement
                    qa_cat = true_cat if RNG.random() > 0.08 else RNG.choice(
                        ["Materials", "Machines", "Methods", "Measurement", "Environment", "Manpower"])
                events.append(dict(
                    event_id=f"QE-{eid}", date=day.date(), source=src, product=r.product,
                    line=r.line, shift=r.shift, supplier=r.supplier, lot=lot,
                    defect_code=miscode(CODE[fam]), description=desc,
                    units_affected=units_aff, cost_usd=round(cost, 2),
                    severity=int(np.clip(RNG.normal(3.4 if src != "NCR" else 2.4, 0.9), 1, 5)),
                    qa_category=qa_cat, capa_id=""))
                truth.append(dict(event_id=f"QE-{eid}", family=fam, true_category=true_cat,
                                  cause_id=(cause if is_planted else "BG")))
    ev = pd.DataFrame(events).sort_values("date").reset_index(drop=True)
    tr = pd.DataFrame(truth).set_index("event_id").loc[ev.event_id].reset_index()

    capa = pd.DataFrame([
        ("CAPA-0128", "2025-12-01", "2026-01-12", "Recalibrate L3 torque drivers", "ASM-TRQ", "Machines"),
        ("CAPA-0141", "2026-03-16", "2026-04-20", "Brightline resin drying spec and incoming moisture test", "DIM-CRK", "Materials"),
        ("CAPA-0149", "2026-03-23", "2026-04-06", "Swing shift o-ring install training and poka-yoke check", "ASM-MISS", "Manpower"),
        ("CAPA-0156", "2026-06-08", "2026-07-13", "Revise label SOP rev C template", "LBL-ERR", "Methods"),
        ("CAPA-0163", "2026-09-01", "2026-09-28", "Recalibrate gauge G-07 and add calibration lockout", "DIM-OOT", "Measurement"),
    ], columns=["capa_id", "opened", "implemented", "title", "target_code", "category"])
    # link events to CAPAs (QA links some, not all)
    fam_for = {"CAPA-0128": "fastener", "CAPA-0141": "crack", "CAPA-0149": "oring",
               "CAPA-0156": "label", "CAPA-0163": "falsereject"}
    for c in capa.itertuples():
        idx = tr.index[(tr.family == fam_for[c.capa_id]) & (tr.cause_id != "BG")]
        opened = pd.Timestamp(c.opened)
        idx = [i for i in idx if pd.Timestamp(ev.at[i, "date"]) <= opened]
        pick = RNG.choice(idx, size=max(3, int(len(idx) * 0.4)), replace=False) if idx else []
        ev.loc[pick, "capa_id"] = c.capa_id

    change = pd.DataFrame([
        ("2025-08-18", "Maintenance", "L1 conveyor belt replaced", "line=L1"),
        ("2025-10-27", "Maintenance", "L3 night shift PM moved to monthly to free capacity", "line=L3;shift=Night"),
        ("2025-12-08", "Software", "MES upgrade 4.2", "all"),
        ("2026-02-02", "Supplier", "Brightline Polymers new resin lot series (BRI-2602)", "supplier=Brightline Polymers"),
        ("2026-02-23", "Supplier", "Corvel Metals new heat-treat vendor", "supplier=Corvel Metals"),
        ("2026-03-02", "People", "Swing shift onboarding cohort (9 new assemblers)", "shift=Swing"),
        ("2026-05-04", "Document", "Labeling SOP-LB-004 rev C effective", "all"),
        ("2026-06-01", "Facility", "L2 HVAC unit taken offline for replacement", "line=L2"),
        ("2026-07-27", "Calibration", "Gauge G-07 calibration due date passed (not recalibrated)", "line=L1"),
        ("2026-10-12", "Product", "S-350 firmware 2.1 release", "product=S-350"),
    ], columns=["date", "type", "description", "scope"])

    causes = pd.DataFrame([
        ("RC1", "Brittle resin lot from supplier", "DIM-CRK", "Materials", "supplier=Brightline Polymers", "2026-02-09", "CAPA-0141", "Effective"),
        ("RC2", "Torque driver drift, PM interval stretched", "ASM-TRQ", "Machines", "line=L3;shift=Night", "2025-11-03", "CAPA-0128", "Recurred"),
        ("RC3", "Label SOP rev C template error", "LBL-ERR", "Methods", "all", "2026-05-04", "CAPA-0156", "Partial"),
        ("RC4", "Humidity on non-climate-controlled sensor line", "BND-FAIL", "Environment", "line=L2", "seasonal", "", ""),
        ("RC5", "Gauge G-07 out of calibration", "DIM-OOT", "Measurement", "line=L1", "2026-08-03", "CAPA-0163", "Effective"),
        ("RC6", "New-hire cohort missing o-ring step", "ASM-MISS", "Manpower", "shift=Swing", "2026-03-02", "CAPA-0149", "Effective"),
    ], columns=["cause_id", "cause", "defect_code", "category", "scope", "start", "capa_id", "expected_capa_verdict"])
    causes.to_csv(out / "ground_truth_causes.csv", index=False)
    ev.to_csv(out / "quality_events.csv", index=False)
    prod.to_csv(out / "production.csv", index=False)
    capa.to_csv(out / "capa.csv", index=False)
    change.to_csv(out / "change_log.csv", index=False)
    env.to_csv(out / "environment.csv", index=False)
    tr.to_csv(out / "ground_truth.csv", index=False)
    print(f"{len(ev):,} events, {prod.units.sum():,} units, {len(capa)} CAPAs -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sample_data")
    main(Path(ap.parse_args().out))
