"""Command line: faultline events.csv [--production ...] --out reports"""
from __future__ import annotations

import argparse
from pathlib import Path

from .engine import run
from .report import render_html, write_excel


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="faultline", description="Automated root cause analysis for quality events.")
    ap.add_argument("events", help="CSV of complaints, NCRs, returns or audit findings")
    ap.add_argument("--production", help="units built per week (week, line, shift, product, supplier, units)")
    ap.add_argument("--capa", help="CAPA log (capa_id, opened, implemented, title, target_code)")
    ap.add_argument("--changes", help="management-of-change log (date, type, description, scope)")
    ap.add_argument("--environment", help="weekly environment readings (week, humidity_pct, temp_f, ...)")
    ap.add_argument("--truth", help="per-event ground truth (sample data only)")
    ap.add_argument("--causes", help="planted causes manifest (sample data only)")
    ap.add_argument("--company", default="Northfield Components")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    res = run(Path(a.events), a.production and Path(a.production), a.capa and Path(a.capa),
              a.changes and Path(a.changes), a.environment and Path(a.environment),
              a.truth and Path(a.truth), a.causes and Path(a.causes))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    html = render_html(res, out / "rca_report.html", a.company)
    xlsx = write_excel(res, out / "rca_findings.xlsx")
    s = res.summary
    print(f"faultline · {s['events']:,} events · ${s['cost']:,.0f} cost of poor quality")
    print(f"  {s['recoded']:,} defect codes corrected ({s['recode_rate']:.0%}); {s['auto_tagged']:,} events auto-classified")
    print(f"  {s['vital_few']} of {s['issues']} issues = 80% of cost; {s['special']} special causes worth ${s['special_cost']:,.0f}")
    for i in res.investigations:
        if i.status != "Chronic":
            print(f"   - {i.name:<28} {i.status:<10} {i.hypothesis}")
    if len(res.capa):
        print(f"  CAPAs effective: {s['capa_effective']} of {s['capa_total']}" + (f"; recurred: {', '.join(s['recurred'])}" if s['recurred'] else ""))
    if res.benchmark and res.benchmark.get("rows"):
        b = res.benchmark
        print(f"  validation: {b['checks_passed']}/{b['checks_total']} checks, {b['causes_fully_found']}/{len(b['rows'])} planted causes fully found")
    for n in res.notes:
        print("  note:", n)
    print(f"  -> {html}\n  -> {xlsx}  ({res.runtime:.1f}s)")


if __name__ == "__main__":
    main()
