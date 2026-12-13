<div align="center">

# ⚡ faultline

**Root cause analysis that reads your quality data the way a good quality engineer would.**
Drop in a year of complaints, NCRs, returns and audit findings. Get the vital few, where each problem lives, when it started, what changed right before, and whether the CAPA actually worked, each answer backed by a statistic.

![Python](https://img.shields.io/badge/python-3.10%2B-fbbf24?style=flat-square)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-fb923c?style=flat-square)
![SciPy](https://img.shields.io/badge/stats-SciPy-2dd4bf?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-a78bfa?style=flat-square)
[![CI](https://github.com/okadabrannon/faultline/actions/workflows/ci.yml/badge.svg)](https://github.com/okadabrannon/faultline/actions/workflows/ci.yml)

### [▶ Open the live RCA report](https://okadabrannon.github.io/faultline/)

<a href="https://okadabrannon.github.io/faultline/"><img src="docs/preview.svg" alt="faultline report" width="960"></a>

</div>

---

## Why RCA usually fails

Most root cause analysis is a whiteboard fishbone filled in from memory. The data that could settle the question is sitting in a spreadsheet, but it is messy in three specific ways:

1. **Defect codes are wrong.** Operators pick codes in a hurry. In the sample data a quarter of them are wrong, so the Pareto chart puts cost in the wrong buckets.
2. **Counts lie without exposure.** A line that builds more of a riskier product will always have more defects. That is not a root cause.
3. **Nobody connects the timeline.** The rate jumped the week after a supplier lot change or an SOP revision, but those live in a different log.

`faultline` fixes all three, then walks each issue through an evidence-backed **5 Whys**.

## What it does

| Step | Question | How |
|---|---|---|
| **1. Correct the codes** | What is this event really? | Confident learning: a text model trained on the noisy codes, out-of-fold probabilities flag events whose description contradicts the code, and those are re-coded |
| **2. Classify into the 6M** | Materials, Machines, Methods, Measurement, Environment or Manpower? | TF-IDF word + character n-grams and logistic regression, trained on the events QA already tagged plus a seed lexicon; calibrated confidence with a review queue |
| **3. Pareto** | Which few issues drive the cost? | Cost of poor quality by corrected issue, line, shift, product and supplier |
| **4. Where** | Where is it concentrated? | Every line, shift, product, supplier and pair tested against the rate expected from units built there, with indirect standardization by product; Poisson tests with Benjamini-Hochberg FDR control |
| **5. When** | When did it start? Is it seasonal? | Exact optimal partitioning (Poisson likelihood with exposure) on the weekly rate per 10,000 units; Spearman correlation with the environment log |
| **6. What changed** | What happened just before? | Each upward change point is matched to the management-of-change log by timing and scope |
| **7. Did the CAPA work** | Is the fix real, and did it stay fixed? | Rate before vs after implementation with an exact conditional Poisson confidence interval, plus a change-point scan of the post period to catch recurrence |

## Results on the sample data

The sample data is a fictional component manufacturer: 4,033 quality events over 17 months, 658k units, 5 CAPAs and a change log. Six root causes are planted, one in each 6M category, and the engine is scored against them.

| Planted cause | faultline's 5 Whys conclusion | CAPA verdict |
|---|---|---|
| Brittle resin lot from a supplier | Cracked housings on parts from Brightline Polymers, starting the week after the new resin lot series | Effective (−91%) |
| Torque driver drift after PM was stretched | Loose fasteners on line L3, Night shift (6.1× expected), starting the week after PM moved to monthly | **Recurred** (looked fixed, came back in June) |
| Label SOP revision error | Labeling errors everywhere, starting the same week SOP rev C took effect | Partial (−50%) |
| Humidity on a non-climate-controlled line | Bond failures on sensor products track humidity (42 vs 10 per 10k units) | no CAPA yet |
| Gauge out of calibration | Dimensional rejects on line L1, the week after G-07's calibration lapsed | Effective (−97%) |
| New-hire cohort skipping a step | Missing seals on the Swing shift, the week the onboarding cohort started | Effective (−90%) |

- **35 of 35 validation checks passed; 6 of 6 causes fully found** (issue, category, where, when, what changed, CAPA verdict).
- Defect codes: **75% correct as entered → 98.6% after correction**.
- 6M category on untagged events: **99%** vs **75%** for a keyword lookup.
- **$760k of the $2.36M cost of poor quality** traces to the six special causes.
- Runs in about 3 seconds.

The sample data is synthetic, so real-world accuracy will be lower. What carries over is the approach: exposure-adjusted, statistically tested, and every finding shows its evidence.

## Quick start

```bash
pip install -e .
python scripts/generate_sample_data.py
faultline sample_data/quality_events.csv \
  --production sample_data/production.csv --capa sample_data/capa.csv \
  --changes sample_data/change_log.csv --environment sample_data/environment.csv \
  --out reports
```

Outputs:

- `reports/rca_report.html`: the interactive report (Pareto with six views, fishbone, an investigation per issue with its rate timeline and change points, CAPA effectiveness, data-quality panel)
- `reports/rca_findings.xlsx`: Summary, Pareto, Root causes (with the 5 Whys), Hotspots, CAPA effectiveness, every event with its corrected code and 6M category, and the review queue

## Your data

Only `events` is required. Everything else makes the analysis sharper.

| File | Columns | Without it |
|---|---|---|
| events *(required)* | `event_id, date, description`; optional `defect_code, cost_usd, line, shift, product, supplier, source, qa_category, capa_id` | — |
| production | `week, line, shift, product, supplier, units` | Hotspots and rates use counts, not exposure |
| capa | `capa_id, opened, implemented, title, target_code` | No CAPA effectiveness |
| change log | `date, type, description, scope` (e.g. `line=L3;shift=Night`) | 5 Whys can't answer "what changed" |
| environment | `week` plus any numeric readings | No seasonality check |

Column names are matched flexibly (`NCR`, `Problem`, `Opened`, `Cost` and similar all work).

## Project layout

```
src/faultline/
  data.py       loading, validation, exposure
  issues.py     defect-code correction (confident learning)
  classify.py   6M classifier with confidence and review queue
  analysis.py   Pareto, standardized hotspots, change points, change-log matching, CAPA effectiveness
  rca.py        per-issue investigation and the 5 Whys
  engine.py     orchestration and ground-truth benchmark
  report.py     interactive HTML report and Excel workbook
scripts/generate_sample_data.py
tests/          10 tests, including recovery of all six planted causes
```

## Honest limits

- Every finding is a **hypothesis backed by data**. Confirm it on the floor before closing a CAPA.
- Hotspots and change points need a few dozen events per issue. Rare, high-severity events need engineering judgment, not statistics.
- The text models learn your plant's vocabulary from your own data. A few hundred QA-tagged events are enough to start.

---

Built by **Brannon Okada** · Blue Peak Intelligence LLC. Nearly nine years in inventory control and audit, now building analytics in Python, SQL and Power BI.
