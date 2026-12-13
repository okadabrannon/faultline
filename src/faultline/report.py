"""Interactive dark report and Excel workbook."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CATEGORIES
from .engine import Result


def _f(x, d=2):
    try:
        return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)
    except (TypeError, ValueError):
        return None


def _payload(res: Result, company: str) -> dict:
    s = res.summary
    ev = res.events
    par = [dict(code=r.code, name=r.issue, events=int(r.events), cost=_f(r.cost), share=_f(r.share, 4),
                cum=_f(r.cum_share, 4), vital=bool(r.vital_few)) for r in res.pareto.itertuples()]
    raw = ev.assign(c=ev.original_code.replace("", "UNCODED")).groupby("c").agg(events=("event_id", "size"), cost=("cost_usd", "sum")).sort_values("cost", ascending=False)
    raw["cum"] = raw.cost.cumsum() / raw.cost.sum()
    paretos = {"Issue": par,
               "Raw code": [dict(name=k, events=int(r.events), cost=_f(r.cost), cum=_f(r.cum, 4)) for k, r in raw.iterrows()]}
    for d, p in res.pareto_dims.items():
        paretos[d.capitalize()] = [dict(name=str(r[d]), events=int(r.events), cost=_f(r.cost), cum=_f(r.cum_share, 4)) for _, r in p.iterrows()]
    invs = []
    for i in res.investigations:
        marks = []
        for c in i.changes:
            m = dict(week=str(i.weeks[list(i.weeks).index(c["week"])].date()), dir=c["direction"])
            if c.get("match"):
                m["label"] = c["match"]["description"]
            if c.get("capa"):
                m["label"] = f"{c['capa']} implemented"
            marks.append(m)
        hs = [dict(where=r.where, events=int(r.events), expected=_f(r.expected, 1), rr=_f(r.rate_ratio), q=float(r.q))
              for r in i.hotspots.head(5).itertuples()] if len(i.hotspots) else []
        rate = np.where(i.expo > 0, i.counts / np.maximum(i.expo, 1) * 1e4, None)
        invs.append(dict(
            code=i.code, name=i.name, category=i.category, status=i.status, events=i.events, cost=_f(i.cost),
            share=_f(i.cost_share, 4), excess=_f(getattr(i, "excess_cost", 0)), where=", ".join(f"{k} {v}" for k, v in i.top.items()),
            scope=i.scope.get("product", []), whys=i.whys, hypothesis=i.hypothesis, verify=i.verify,
            weeks=[str(w.date()) for w in i.weeks], rate=[_f(x, 2) for x in rate],
            segs=[dict(start=str(r.start.date()), end=str(r.end.date()), rate=_f(r.rate, 2)) for r in i.segs.itertuples()],
            marks=marks, hotspots=hs, env=i.env, needs_capa=bool(getattr(i, "needs_capa", False)),
            capa=[dict(id=c["capa_id"], verdict=c["verdict"]) for c in getattr(i, "capa", [])],
            terms=res.issues.terms.get(i.code, []),
        ))
    cap = []
    for r in res.capa.itertuples() if len(res.capa) else []:
        cap.append(dict(id=r.capa_id, title=r.title, issue=r.issue_name, scope=r.scope,
                        implemented=str(pd.Timestamp(r.implemented).date()), pre=_f(r.pre_rate), post=_f(r.post_rate),
                        rr=_f(r.rate_ratio, 3), lo=_f(r.ci_low, 3), hi=_f(r.ci_high, 3), verdict=r.verdict,
                        recurred=str(pd.Timestamp(r.recurred_on).date()) if pd.notna(r.recurred_on) else None,
                        recurred_rate=_f(r.recurred_rate)))
    fb = [dict(category=r.category, events=int(r.events), cost=_f(r.cost), share=_f(r.share, 4),
               top=[t for t in r.top]) for r in res.fishbone.itertuples()]
    # code-correction flows (raw -> corrected) for the data-quality panel
    flows = (ev[ev.original_code != ev.code].groupby(["original_code", "code"]).size().sort_values(ascending=False).head(8))
    review = ev[ev.needs_review].head(12)
    bench = None
    if res.benchmark:
        b = res.benchmark
        bench = dict(raw=_f(b["raw_code_acc"], 4), fixed=_f(b["fixed_code_acc"], 4), cat=_f(b["cat_acc"], 4),
                     kw=_f(b["kw_acc"], 4), passed=b.get("checks_passed"), total=b.get("checks_total"),
                     full=b.get("causes_fully_found"), rows=[dict(r, checks={k: (None if v is None else bool(v)) for k, v in r["checks"].items()}) for r in b.get("rows", [])])
    return dict(
        company=company, generated=datetime.now().strftime("%b %d, %Y"),
        s={k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in s.items()},
        paretos=paretos, invs=invs, capa=cap, fishbone=fb,
        flows=[dict(src=a, dst=b, n=int(n)) for (a, b), n in flows.items()],
        names=res.issues.names,
        review=[dict(id=r.event_id, text=r.description[:90], cat=r.category, conf=_f(r.category_confidence, 2)) for r in review.itertuples()],
        clf=dict(cv=_f(res.clf.cv_accuracy, 4), n=res.clf.n_train, terms=res.clf.top_terms),
        bench=bench, runtime=_f(res.runtime, 1), notes=res.notes,
    )


def render_html(res: Result, path, company: str = "Northfield Components") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.replace("__DATA__", json.dumps(_payload(res, company), default=str)), encoding="utf-8")
    return path


def write_excel(res: Result, path) -> Path:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    path = Path(path)
    s = res.summary
    summary = pd.DataFrame([
        ("Quality events", s["events"]), ("Cost of poor quality ($)", round(s["cost"], 2)),
        ("Issues found", s["issues"]), ("Vital few issues (80% of cost)", s["vital_few"]),
        ("Defect codes corrected", s["recoded"]), ("Events auto-classified (6M)", s["auto_tagged"]),
        ("Special causes found", s["special"]), ("Cost traceable to special causes ($)", round(s["special_cost"], 2)),
        ("CAPAs effective", f"{s['capa_effective']} of {s['capa_total']}"),
        ("Issues needing a CAPA", ", ".join(s["needs_capa"]) or "none"),
    ], columns=["Metric", "Value"])
    rca = []
    for i in res.investigations:
        row = dict(issue=i.name, code=i.code, status=i.status, category=i.category, events=i.events,
                   cost=round(i.cost, 2), cost_share=round(i.cost_share, 4), special_cause_cost=round(getattr(i, "excess_cost", 0), 2),
                   hotspot=", ".join(f"{k}={v}" for k, v in i.top.items()), hypothesis=i.hypothesis, verify=i.verify)
        for n, w in enumerate(i.whys, 1):
            row[f"why_{n}"] = f"{w['q']} {w['a']}"
        rca.append(row)
    hs = pd.concat([i.hotspots.assign(issue=i.name)[["issue", "where", "events", "expected", "rate_ratio", "q"]]
                    for i in res.investigations if len(i.hotspots)] or [pd.DataFrame()], ignore_index=True)
    ev = res.events[["event_id", "date", "source", "product", "line", "shift", "supplier", "description",
                     "original_code", "code", "issue", "qa_category", "category", "category_confidence",
                     "needs_review", "cost_usd", "capa_id"]].rename(columns={"code": "corrected_code", "category": "category_6m"})
    sheets = {"Summary": summary, "Pareto": res.pareto, "Root causes": pd.DataFrame(rca), "Hotspots": hs,
              "CAPA effectiveness": res.capa, "Events": ev, "Review queue": ev[ev.needs_review]}
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df = df.copy()
            for c in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[c]):
                    df[c] = df[c].dt.date
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="1F1A10")
            for i, col in enumerate(df.columns, 1):
                width = min(60, max(10, int(df[col].astype(str).str.len().quantile(0.9) if len(df) else 10) + 2, len(str(col)) + 2))
                ws.column_dimensions[get_column_letter(i)].width = width
            ws.freeze_panes = "A2"
            if name == "Root causes":
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>faultline · Root Cause Analysis</title>
<style>
:root{--bg:#09080b;--p:rgba(255,255,255,.035);--l:rgba(255,255,255,.085);--t:#f3efe8;--m:#a39c92;--f:#6c665e;
--am:#fbbf24;--or:#fb923c;--te:#2dd4bf;--ro:#fb7185;--vi:#a78bfa;--sk:#38bdf8;--li:#a3e635}
*{box-sizing:border-box;margin:0;padding:0}html{background:var(--bg)}
body{font:14px/1.5 "Segoe UI",Inter,system-ui,sans-serif;color:var(--t);min-height:100vh;overflow-x:hidden}
body:before{content:"";position:fixed;inset:0;z-index:-1;background:
radial-gradient(900px 520px at 88% -8%,rgba(251,191,36,.16),transparent 60%),
radial-gradient(760px 480px at -6% 32%,rgba(45,212,191,.11),transparent 60%),
radial-gradient(700px 520px at 60% 110%,rgba(251,113,133,.10),transparent 60%)}
body:after{content:"";position:fixed;inset:0;z-index:-1;opacity:.5;background-image:linear-gradient(rgba(255,255,255,.025) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.025) 1px,transparent 1px);background-size:44px 44px;mask-image:radial-gradient(circle at 50% 0,#000,transparent 75%)}
.w{max-width:1380px;margin:0 auto;padding:34px 28px 56px}.num{font-variant-numeric:tabular-nums}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;flex-wrap:wrap;margin-bottom:24px}
.logo{display:flex;gap:14px;align-items:center}.mark{width:48px;height:48px;border-radius:15px;display:grid;place-items:center;background:linear-gradient(135deg,rgba(251,191,36,.25),rgba(251,113,133,.18));border:1px solid rgba(251,191,36,.45);box-shadow:0 0 28px rgba(251,191,36,.25)}
.ey{font-size:11px;letter-spacing:.22em;text-transform:uppercase;font-weight:700;background:linear-gradient(90deg,var(--am),var(--or),var(--ro));-webkit-background-clip:text;background-clip:text;color:transparent}
h1{font-size:29px;letter-spacing:-.02em}.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:12px;color:var(--m);padding:6px 12px;border-radius:99px;background:var(--p);border:1px solid var(--l)}.chip b{color:var(--t)}
.card{background:linear-gradient(180deg,rgba(255,255,255,.045),rgba(255,255,255,.02));border:1px solid var(--l);border-radius:20px;padding:20px;backdrop-filter:blur(10px);position:relative;overflow:hidden}
.card h2{font-size:13px;color:var(--m);font-weight:600;margin-bottom:14px;display:flex;justify-content:space-between;gap:10px;align-items:baseline;flex-wrap:wrap}
.sub{color:var(--f);font-weight:400;font-size:12px}.g{display:grid;gap:16px;margin-bottom:16px}
.k5{grid-template-columns:repeat(5,1fr)}.c2{grid-template-columns:1.25fr 1fr}.c21{grid-template-columns:1fr 1fr}
@media(max-width:1100px){.k5{grid-template-columns:repeat(2,1fr)}.c2,.c21{grid-template-columns:1fr}}
.kpi:after{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:var(--c,var(--am));box-shadow:0 0 18px var(--c,var(--am))}
.lb{font-size:11px;color:var(--m);text-transform:uppercase;letter-spacing:.08em}.v{font-size:27px;font-weight:750;margin-top:6px;letter-spacing:-.02em}.s{font-size:12px;color:var(--f)}
table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;color:var(--m);font-size:11px;text-transform:uppercase;letter-spacing:.07em;padding:9px 10px;border-bottom:1px solid var(--l);font-weight:600;white-space:nowrap}
td{padding:9px 10px;border-bottom:1px solid rgba(255,255,255,.05);vertical-align:top}tr:hover td{background:rgba(255,255,255,.02)}
.r{text-align:right}.pill{font-size:11px;padding:2px 9px;border-radius:99px;border:1px solid;display:inline-block;white-space:nowrap}
.seg{display:inline-flex;border:1px solid var(--l);border-radius:11px;overflow:hidden;flex-wrap:wrap}.seg button{background:transparent;border:0;color:var(--m);padding:6px 12px;font:inherit;font-size:12px;cursor:pointer}
.seg button.on{background:rgba(251,191,36,.16);color:var(--t)}
svg text{font-family:inherit}.ax{fill:var(--f);font-size:11px}
.tip{position:fixed;pointer-events:none;background:rgba(18,14,10,.95);border:1px solid var(--l);border-radius:12px;padding:9px 12px;font-size:12px;opacity:0;transition:opacity .1s;z-index:9;min-width:150px;max-width:320px}
.callout{font-size:12.5px;color:var(--m);margin-top:12px;padding:11px 14px;border-radius:12px;background:rgba(251,191,36,.06);border:1px solid rgba(251,191,36,.2)}.callout b{color:var(--t)}
.issues{display:grid;grid-template-columns:270px 1fr;gap:16px}@media(max-width:1000px){.issues{grid-template-columns:1fr}}
.list button{display:block;width:100%;text-align:left;background:var(--p);border:1px solid var(--l);border-radius:14px;padding:11px 13px;margin-bottom:8px;color:var(--t);font:inherit;cursor:pointer;transition:.15s}
.list button:hover{border-color:rgba(251,191,36,.35)}.list button.on{border-color:var(--am);background:rgba(251,191,36,.08);box-shadow:0 0 22px rgba(251,191,36,.12)}
.list .n{font-weight:650;font-size:13.5px}.list .d{font-size:12px;color:var(--m);display:flex;justify-content:space-between;margin-top:3px}
.ladder{display:grid;gap:8px;margin:6px 0 4px}.step{display:grid;grid-template-columns:34px 1fr;gap:12px;align-items:start;padding:11px 13px;border-radius:14px;background:rgba(0,0,0,.22);border:1px solid var(--l)}
.step .b{width:30px;height:30px;border-radius:10px;display:grid;place-items:center;font-weight:750;font-size:13px;color:#1a1306;background:linear-gradient(135deg,var(--am),var(--or))}
.step .q{font-size:11px;color:var(--m);text-transform:uppercase;letter-spacing:.07em}.step .a{font-size:13.5px;margin-top:2px}.step .e{font-size:11.5px;color:var(--f);margin-top:3px}
.hyp{margin-top:12px;padding:13px 15px;border-radius:14px;background:linear-gradient(135deg,rgba(251,191,36,.12),rgba(251,113,133,.08));border:1px solid rgba(251,191,36,.35)}
.hyp .lb{color:var(--am)}.hyp p{margin-top:4px;font-size:14px}.ver{margin-top:10px;font-size:12.5px;color:var(--m)}.ver b{color:var(--te)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--m);margin-top:8px}.legend i{display:inline-block;width:12px;height:12px;border-radius:4px;margin-right:6px;vertical-align:-1px}
.bench{display:grid;grid-template-columns:repeat(6,1fr);gap:6px}.ck{width:22px;height:22px;border-radius:7px;display:inline-grid;place-items:center;font-size:12px;font-weight:700}
.method{font-size:12.5px;color:var(--m);line-height:1.7}.method b{color:var(--t)}
footer{color:var(--f);font-size:12px;margin-top:22px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px}
</style></head><body><div class="w">
<header><div class="logo"><div class="mark"><svg width="26" height="26" viewBox="0 0 24 24" fill="none"><path d="M3 12h5l2-5 4 10 2-5h5" stroke="#fbbf24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
<div><div class="ey" id="ey"></div><h1>Root Cause Analysis</h1></div></div><div class="chips" id="chips"></div></header>
<div class="g k5" id="kpis"></div>

<div class="g c2">
 <div class="card"><h2><span>The vital few <span class="sub">· Pareto of cost of poor quality</span></span><span class="seg" id="pseg"></span></h2><svg id="pareto" width="100%" height="330"></svg><div class="callout" id="pnote"></div></div>
 <div class="card"><h2><span>Fishbone <span class="sub">· every event sorted into the 6M categories</span></span></h2><svg id="fish" width="100%" height="380"></svg><div class="legend" id="flegend"></div></div>
</div>

<div class="card" style="margin-bottom:16px"><h2><span>Investigations <span class="sub">· evidence-backed 5 Whys for each issue</span></span><span class="sub" id="invsub"></span></h2>
 <div class="issues"><div class="list" id="ilist"></div><div id="idetail"></div></div></div>

<div class="g c21">
 <div class="card"><h2><span>CAPA effectiveness <span class="sub">· did the fix actually move the rate?</span></span></h2><div id="capa"></div><div class="callout" id="capanote"></div></div>
 <div class="card"><h2><span>Data you can trust <span class="sub">· defect codes corrected and events classified</span></span></h2><div id="dq"></div></div>
</div>

<div class="card" id="benchcard" style="margin-bottom:16px;display:none"><h2><span>Ground-truth validation <span class="sub">· six causes were planted in the sample data; did the engine find them?</span></span><span class="sub" id="benchsub"></span></h2><div id="bench"></div></div>

<div class="card method"><h2><span>Method</span></h2>
<p><b>1. Fix the codes.</b> Operators mis-code defects, so cost lands in the wrong bucket. A text model is trained on the noisy codes themselves; out-of-fold probabilities (confident learning) flag events whose description strongly contradicts the code, and those are re-coded.
<b>2. Classify into the 6M.</b> TF-IDF word and character n-grams with logistic regression learn from the events QA already tagged (plus a small seed lexicon) and classify the rest, with a confidence score; low-confidence calls go to a review queue.
<b>3. Pareto.</b> Cost of poor quality by corrected issue, line, shift, product and supplier; the vital few are the issues inside the first 80% of cost.
<b>4. Where.</b> For each issue, every line, shift, product and supplier (and every pair) is tested against the rate expected from units built there, with indirect standardization by product so a line is not blamed for the products it builds. Poisson tests with Benjamini-Hochberg false-discovery control.
<b>5. When.</b> Exact optimal partitioning finds step changes in the weekly rate per 10,000 units; weekly rates are also tested against the environment log.
<b>6. What changed.</b> Each upward change point is matched to the management-of-change log by timing (up to six weeks before) and scope.
<b>7. Did the CAPA work.</b> Rate before the problem was contained vs after implementation (with a two-week lag), an exact conditional Poisson confidence interval on the rate ratio, and a change-point scan of the post period to catch recurrence.</p>
<p style="margin-top:10px">Every finding is a hypothesis backed by data, not a verdict. Confirm it on the floor before closing a CAPA.</p></div>
<footer><span>faultline · Blue Peak Intelligence</span><span id="foot"></span></footer>
</div><div class="tip" id="tip"></div>
<script>
const D=__DATA__;const S=D.s;
const $=id=>document.getElementById(id);const NS="http://www.w3.org/2000/svg";
const money=v=>v==null?"–":(Math.abs(v)>=1e6?"$"+(v/1e6).toFixed(2)+"M":Math.abs(v)>=1e3?"$"+(v/1e3).toFixed(0)+"k":"$"+Math.round(v));
const pct=(v,d=0)=>v==null?"–":(v*100).toFixed(d)+"%";const fmt=v=>Number(v).toLocaleString();
const CAT={Materials:"#a78bfa",Machines:"#38bdf8",Methods:"#fbbf24",Measurement:"#2dd4bf",Environment:"#a3e635",Manpower:"#fb7185"};
const STC={Active:"#fb7185",Recurred:"#fb7185",Seasonal:"#a3e635",Contained:"#2dd4bf",Hotspot:"#fbbf24",Chronic:"#a39c92"};
const VC={Effective:"#2dd4bf",Partial:"#fbbf24","Not effective":"#fb7185",Recurred:"#fb7185"};
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function pill(t,c){return `<span class="pill" style="color:${c};border-color:${c}55;background:${c}14">${t}</span>`}
const tip=$("tip");function showTip(e,h){tip.innerHTML=h;tip.style.opacity=1;tip.style.left=Math.min(e.clientX+14,innerWidth-330)+"px";tip.style.top=(e.clientY+14)+"px"}function hideTip(){tip.style.opacity=0}

$("ey").textContent=D.company+" · faultline";
$("chips").innerHTML=[`<b>${fmt(S.events)}</b> quality events`,S.units?`<b>${fmt(Math.round(S.units))}</b> units built`:"",`<b>${S.start}</b> → <b>${S.end}</b>`,`<b>${S.issues}</b> issues`].filter(Boolean).map(x=>`<span class="chip">${x}</span>`).join("");
const K=[
 ["Cost of poor quality",money(S.cost),`${fmt(S.events)} complaints, NCRs, returns and audit findings`,"var(--am)"],
 ["Traceable to special causes",money(S.special_cost),`${S.special} fixable causes found, ${pct(S.special_cost/S.cost)} of the total`,"var(--ro)"],
 ["Defect codes corrected",fmt(S.recoded),`${pct(S.recode_rate)} of events were coded to the wrong defect`,"var(--te)"],
 ["CAPAs that worked",`${S.capa_effective} of ${S.capa_total}`,S.recurred.length?`${S.recurred.join(", ")} came back after it was closed`:"no recurrences",S.recurred.length?"var(--or)":"var(--te)"],
 ["Need a CAPA now",S.needs_capa.length,S.needs_capa.join(" · ")||"none","var(--vi)"]];
$("kpis").innerHTML=K.map(k=>`<div class="card kpi" style="--c:${k[3]}"><div class="lb">${k[0]}</div><div class="v num">${k[1]}</div><div class="s">${k[2]}</div></div>`).join("");

// ---------------- Pareto
let PV="Issue";
function drawPareto(){const svg=$("pareto");svg.innerHTML="";const W=svg.clientWidth||700,H=330,m={l:58,r:44,t:14,b:78};
 const rows=D.paretos[PV].slice(0,12);const max=Math.max(...rows.map(r=>r.cost));const bw=(W-m.l-m.r)/rows.length;
 const y=v=>m.t+(H-m.t-m.b)*(1-v/max),yc=v=>m.t+(H-m.t-m.b)*(1-v);
 for(let i=0;i<=4;i++){const v=max*i/4;el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),stroke:"rgba(255,255,255,.06)"},svg);el("text",{x:m.l-8,y:y(v)+4,"text-anchor":"end",class:"ax"},svg).textContent=money(v)}
 [0,.5,.8,1].forEach(v=>{el("text",{x:W-m.r+8,y:yc(v)+4,class:"ax"},svg).textContent=pct(v)});
 el("line",{x1:m.l,x2:W-m.r,y1:yc(.8),y2:yc(.8),stroke:"rgba(251,113,133,.45)","stroke-dasharray":"4 4"},svg);
 const defs=el("defs",{},svg);const gr=el("linearGradient",{id:"pg",x1:0,y1:0,x2:0,y2:1},defs);el("stop",{offset:0,"stop-color":"#fbbf24"},gr);el("stop",{offset:1,"stop-color":"#fb923c","stop-opacity":.55},gr);
 rows.forEach((r,i)=>{const x=m.l+i*bw+bw*.16,w=bw*.68;const vital=r.vital!==undefined?r.vital:(i===0||rows[i-1].cum<.8);
  const b=el("rect",{x,y:y(r.cost),width:w,height:H-m.b-y(r.cost),rx:6,fill:vital?"url(#pg)":"rgba(255,255,255,.14)"},svg);
  b.onmousemove=e=>showTip(e,`<b>${r.name}</b><br>${money(r.cost)} · ${fmt(r.events)} events<br>cumulative ${pct(r.cum)}`);b.onmouseleave=hideTip;
  const t=el("text",{x:x+w/2,y:H-m.b+14,"text-anchor":"end",class:"ax",transform:`rotate(-32 ${x+w/2} ${H-m.b+14})`},svg);t.textContent=r.name.length>22?r.name.slice(0,21)+"…":r.name});
 const pts=rows.map((r,i)=>[m.l+i*bw+bw/2,yc(r.cum)]);
 el("path",{d:"M"+pts.map(p=>p.join(",")).join("L"),fill:"none",stroke:"#fb7185","stroke-width":2.5,filter:"drop-shadow(0 0 6px rgba(251,113,133,.6))"},svg);
 pts.forEach(p=>el("circle",{cx:p[0],cy:p[1],r:3.5,fill:"#09080b",stroke:"#fb7185","stroke-width":2},svg));
 const notes={"Issue":`<b>${S.vital_few} of ${S.issues} issues</b> account for 80% of the cost. Issues are built from corrected defect codes, not the raw ones.`,
 "Raw code":`This is what the raw defect codes say. <b>${pct(S.recode_rate)} of codes were wrong</b>, so this view moves cost between buckets; compare it with the Issue view.`};
 $("pnote").innerHTML=notes[PV]||`Cost of poor quality by ${PV.toLowerCase()}. Raw totals here mix together products with different risk; the investigations below adjust for that.`}
$("pseg").innerHTML=Object.keys(D.paretos).map(k=>`<button data-k="${k}" class="${k===PV?"on":""}">${k}</button>`).join("");
$("pseg").onclick=e=>{if(!e.target.dataset.k)return;PV=e.target.dataset.k;[...$("pseg").children].forEach(b=>b.classList.toggle("on",b.dataset.k===PV));drawPareto()};

// ---------------- Fishbone
function drawFish(){const svg=$("fish");svg.innerHTML="";const W=svg.clientWidth||560,H=380,cy=H/2;const sx=20,hx=W-116;
 el("path",{d:`M${sx+22},${cy}L${hx},${cy}`,stroke:"rgba(255,255,255,.35)","stroke-width":3},svg);
 el("path",{d:`M${sx},${cy-24}L${sx+24},${cy}L${sx},${cy+24}Z`,fill:"rgba(255,255,255,.18)"},svg);
 const head=el("g",{},svg);el("rect",{x:hx,y:cy-42,width:108,height:84,rx:16,fill:"rgba(251,191,36,.12)",stroke:"#fbbf24"},head);
 el("text",{x:hx+54,y:cy-14,"text-anchor":"middle",fill:"#a39c92","font-size":9.5,"letter-spacing":".06em"},head).textContent="COST OF QUALITY";
 el("text",{x:hx+54,y:cy+10,"text-anchor":"middle",fill:"#f3efe8","font-size":20,"font-weight":750},head).textContent=money(S.cost);
 el("text",{x:hx+54,y:cy+28,"text-anchor":"middle",fill:"#a39c92","font-size":10.5},head).textContent=fmt(S.events)+" events";
 const fb=D.fishbone;const maxc=Math.max(...fb.map(f=>f.cost));const span=(hx-sx-30)/3;
 fb.forEach((f,i)=>{const top=i<3,col=i%3;const x1=sx+30+col*span+span*.42,x2=x1+span*.42;const yb=top?78:H-78;const c=CAT[f.category];
  const g=el("g",{style:"cursor:pointer"},svg);
  el("line",{x1,y1:yb,x2,y2:cy,stroke:c,"stroke-width":2+7*f.cost/maxc,"stroke-linecap":"round",opacity:.9,filter:`drop-shadow(0 0 5px ${c}88)`},g);
  const lines=[[f.category,c,12.5,700],[money(f.cost)+" · "+pct(f.share),"#f3efe8",12,650],...f.top.slice(0,2).map(t=>[t.length>22?t.slice(0,21)+"…":t,"#a39c92",10.5,400])];
  const ys=top?[14,29,45,59]:[H-6,H-21,H-37,H-51];
  const order=top?lines:lines;order.forEach((L,j)=>{el("text",{x:x1,y:ys[j],"text-anchor":"middle",fill:L[1],"font-size":L[2],"font-weight":L[3]},g).textContent=L[0]});
  g.onmousemove=e=>showTip(e,`<b style="color:${c}">${f.category}</b><br>${money(f.cost)} · ${fmt(f.events)} events<br>${f.top.join("<br>")}`);g.onmouseleave=hideTip});
 $("flegend").innerHTML=`Bone thickness = cost; under each category are its two costliest issues. Categories come from QA tags where they exist and the 6M classifier everywhere else (${fmt(S.auto_tagged)} events auto-classified).`}

// ---------------- Investigations
let CUR=0;const INV=D.invs;
function listInv(){const order=INV.map((v,i)=>[v,i]).sort((a,b)=>(b[0].excess||0)-(a[0].excess||0)||b[0].cost-a[0].cost);
 $("ilist").innerHTML=order.map(([v,i])=>`<button data-i="${i}" class="${i===CUR?"on":""}"><div class="n">${v.name}</div><div class="d"><span>${pill(v.status,STC[v.status]||"#a39c92")}</span><span class="num">${money(v.cost)}</span></div></button>`).join("");
 $("invsub").textContent=`${S.special} special causes · ${INV.length-S.special} chronic or background issues`;
 $("ilist").onclick=e=>{const b=e.target.closest("button");if(!b)return;CUR=+b.dataset.i;listInv();detail()}}
function spark(v){const svg=document.createElementNS(NS,"svg");svg.setAttribute("width","100%");svg.setAttribute("height","210");
 setTimeout(()=>{const W=svg.clientWidth||700,H=210,m={l:42,r:14,t:16,b:26};const n=v.rate.length;const vals=v.rate.map(x=>x==null?0:x);const max=Math.max(...vals,1)*1.12;
  const x=i=>m.l+(W-m.l-m.r)*i/(n-1),y=r=>m.t+(H-m.t-m.b)*(1-r/max);
  for(let i=0;i<=3;i++){const r=max*i/3;el("line",{x1:m.l,x2:W-m.r,y1:y(r),y2:y(r),stroke:"rgba(255,255,255,.06)"},svg);el("text",{x:m.l-6,y:y(r)+4,"text-anchor":"end",class:"ax"},svg).textContent=r.toFixed(0)}
  const idx=d=>v.weeks.indexOf(d);
  v.segs.forEach(s=>{const a=idx(s.start),b=idx(s.end);el("rect",{x:x(a),y:y(s.rate)-1,width:Math.max(2,x(b)-x(a)),height:3,rx:1.5,fill:"#fbbf24",opacity:.85},svg)});
  const c=CAT[v.category]||"#fbbf24";
  el("path",{d:"M"+vals.map((r,i)=>x(i)+","+y(r)).join("L")+`L${x(n-1)},${y(0)}L${x(0)},${y(0)}Z`,fill:c,opacity:.12},svg);
  el("path",{d:"M"+vals.map((r,i)=>x(i)+","+y(r)).join("L"),fill:"none",stroke:c,"stroke-width":1.6,opacity:.9},svg);
  v.marks.forEach(mk=>{const i=idx(mk.week);if(i<0)return;const col=mk.dir==="up"?"#fb7185":"#2dd4bf";
   el("line",{x1:x(i),x2:x(i),y1:m.t,y2:H-m.b,stroke:col,"stroke-dasharray":"3 3"},svg);
   const g=el("g",{style:"cursor:help"},svg);el("circle",{cx:x(i),cy:m.t+4,r:6,fill:col},g);
   g.onmousemove=e=>showTip(e,`<b>${mk.dir==="up"?"Rate jumped":"Rate dropped"}</b> week of ${mk.week}${mk.label?"<br>"+mk.label:""}`);g.onmouseleave=hideTip});
  [0,Math.floor(n/3),Math.floor(2*n/3),n-1].forEach((i,j)=>el("text",{x:x(i),y:H-8,"text-anchor":j===0?"start":j===3?"end":"middle",class:"ax"},svg).textContent=v.weeks[i].slice(0,7));
  const hov=el("rect",{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:"transparent"},svg);
  hov.onmousemove=e=>{const r=svg.getBoundingClientRect();const i=Math.max(0,Math.min(n-1,Math.round((e.clientX-r.left-m.l)/(W-m.l-m.r)*(n-1))));showTip(e,`Week of ${v.weeks[i]}<br><b>${vals[i].toFixed(1)}</b> per 10k units`)};hov.onmouseleave=hideTip},0);
 return svg}
function detail(){const v=INV[CUR];const c=CAT[v.category]||"#fbbf24";
 const capa=v.capa.length?v.capa.map(x=>pill(x.id+" · "+x.verdict,VC[x.verdict]||"#a39c92")).join(" "):(v.needs_capa?pill("No CAPA yet","#fb7185"):"");
 const hs=v.hotspots.length?`<table style="margin-top:10px"><tr><th>Where</th><th class="r">Events</th><th class="r">Expected</th><th class="r">Rate ratio</th></tr>${v.hotspots.map(h=>`<tr><td>${h.where}</td><td class="r num">${h.events}</td><td class="r num">${h.expected}</td><td class="r num"><b>${h.rr.toFixed(1)}×</b></td></tr>`).join("")}</table>`:"";
 $("idetail").innerHTML=`<div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center">
 <div><div style="font-size:20px;font-weight:720">${v.name}</div><div class="s">${v.code} · ${fmt(v.events)} events · ${money(v.cost)} (${pct(v.share)}) · top words: ${v.terms.slice(0,5).join(", ")}</div></div>
 <div>${pill(v.category,c)} ${pill(v.status,STC[v.status]||"#a39c92")} ${capa}</div></div>
 <div class="lb" style="margin-top:14px">Weekly rate per 10,000 units ${v.where?"· "+v.where:""} <span class="sub">— amber bars are detected regimes, markers are change points</span></div><div id="spk"></div>
 <div class="g c21" style="margin:10px 0 0"><div><div class="ladder">${v.whys.map((w,i)=>`<div class="step"><div class="b">${i+1}</div><div><div class="q">${w.q}</div><div class="a">${w.a}</div><div class="e">${w.evidence}</div></div></div>`).join("")}</div></div>
 <div><div class="hyp"><div class="lb">Root cause hypothesis</div><p>${v.hypothesis}</p>${v.excess?`<div class="s" style="margin-top:6px">Worth <b style="color:#f3efe8">${money(v.excess)}</b> in excess cost over this issue's own baseline</div>`:""}</div>
 <div class="ver"><b>Verify on the floor:</b> ${v.verify}</div>${hs}</div></div>`;
 $("spk").appendChild(spark(v))}

// ---------------- CAPA
function drawCapa(){if(!D.capa.length){$("capa").innerHTML='<div class="s">No CAPA file supplied.</div>';return}
 $("capa").innerHTML=`<table><tr><th>CAPA</th><th>Fix</th><th class="r">Before</th><th class="r">After</th><th>Change in rate (95% CI)</th><th>Verdict</th></tr>${D.capa.map(r=>{
  const w=150,sc=v=>Math.max(0,Math.min(w,w*(v)/2));const lo=r.lo??0,hi=Math.min(r.hi??2,2);
  const bar=`<svg width="${w}" height="16"><rect x="0" y="7" width="${w}" height="2" fill="rgba(255,255,255,.1)"/><line x1="${sc(1)}" x2="${sc(1)}" y1="2" y2="14" stroke="rgba(255,255,255,.35)"/><rect x="${sc(lo)}" y="5" width="${Math.max(2,sc(hi)-sc(lo))}" height="6" rx="3" fill="${VC[r.verdict]}" opacity=".45"/><circle cx="${sc(Math.min(r.rr,2))}" cy="8" r="4" fill="${VC[r.verdict]}"/></svg>`;
  return `<tr><td><b>${r.id}</b><div class="s">${r.implemented}</div></td><td>${r.title}<div class="s">${r.issue}${r.scope!=="all"?" · "+r.scope:""}</div></td><td class="r num">${r.pre}</td><td class="r num">${r.post}</td><td>${bar}<div class="s">${r.rr!=null?((1-r.rr)>=0?"−"+pct(1-r.rr):"+"+pct(r.rr-1)):"–"}</div></td><td>${pill(r.verdict,VC[r.verdict])}${r.recurred?`<div class="s">back since ${r.recurred}</div>`:""}</td></tr>`}).join("")}</table>`;
 const rec=D.capa.filter(r=>r.recurred);
 $("capanote").innerHTML=(rec.length?`<b>${rec.map(r=>r.id).join(", ")} looked effective, then the problem came back</b> (${rec.map(r=>`${r.recurred_rate} per 10k since ${r.recurred}`).join("; ")}). The fix treated the symptom; the root cause is still in place. `:"")+"Rates are events per 10,000 units in the CAPA's scope. A verdict of Effective needs the upper end of the 95% interval below a 50% reduction line."}

// ---------------- Data quality
function drawDQ(){const b=D.bench;
 $("dq").innerHTML=`<div class="g" style="grid-template-columns:repeat(3,1fr);margin-bottom:12px">
 <div class="card kpi" style="--c:var(--te);padding:14px"><div class="lb">Codes corrected</div><div class="v num" style="font-size:22px">${fmt(S.recoded)}</div><div class="s">${pct(S.recode_rate)} of events</div></div>
 <div class="card kpi" style="--c:var(--vi);padding:14px"><div class="lb">Auto-classified</div><div class="v num" style="font-size:22px">${fmt(S.auto_tagged)}</div><div class="s">QA had tagged ${fmt(S.tagged)}</div></div>
 <div class="card kpi" style="--c:var(--am);padding:14px"><div class="lb">Review queue</div><div class="v num" style="font-size:22px">${fmt(S.review)}</div><div class="s">low-confidence calls</div></div></div>
 <div class="lb">Most common code corrections</div><table style="margin-top:4px"><tr><th>Coded as</th><th></th><th>Description says</th><th class="r">Events</th></tr>${D.flows.map(f=>`<tr><td>${f.src||"(blank)"}</td><td style="color:var(--am)">→</td><td>${D.names[f.dst]||f.dst} <span class="s">${f.dst}</span></td><td class="r num">${f.n}</td></tr>`).join("")}</table>
 <div class="callout">The 6M classifier agrees with QA's own tags <b>${pct(D.clf.cv)}</b> of the time in 5-fold cross-validation (QA tags themselves are not perfect).${b?` Against the true causes in the sample data: raw codes <b>${pct(b.raw)}</b> correct, corrected codes <b>${pct(b.fixed,1)}</b>; 6M category <b>${pct(b.cat,1)}</b> vs <b>${pct(b.kw)}</b> for a keyword lookup.`:""}</div>`}

// ---------------- Benchmark
function drawBench(){const b=D.bench;if(!b||!b.rows.length)return;$("benchcard").style.display="";
 $("benchsub").innerHTML=`${pill(`${b.passed} of ${b.total} checks passed`,"#2dd4bf")} ${pill(`${b.full} of ${b.rows.length} causes fully found`,"#fbbf24")}`;
 const cols=[["issue","Top issue"],["category","6M category"],["where","Where"],["when","When"],["what_changed","What changed"],["capa","CAPA verdict"]];
 const ck=v=>v===null?`<span class="ck" style="color:#6c665e;background:rgba(255,255,255,.04)">–</span>`:v?`<span class="ck" style="color:#09080b;background:#2dd4bf">✓</span>`:`<span class="ck" style="color:#09080b;background:#fb7185">✕</span>`;
 $("bench").innerHTML=`<table><tr><th>Planted cause</th><th>Truth</th><th>Engine found</th>${cols.map(c=>`<th style="text-align:center">${c[1]}</th>`).join("")}</tr>${b.rows.map(r=>`<tr><td><b>${r.cause}</b><div class="s">${r.cause_id}</div></td><td><span class="s">${pill(r.category,CAT[r.category])} ${r.scope} · ${r.start}${r.capa?" · "+r.capa+" "+r.expected:""}</span></td><td>${r.found}<div class="s">${r.got_where}${r.capa?" · "+r.got:""}</div></td>${cols.map(c=>`<td style="text-align:center">${ck(r.checks[c[0]])}</td>`).join("")}</tr>`).join("")}</table>`}

$("foot").textContent=`Generated ${D.generated} · ${D.runtime}s`;
function all(){drawPareto();drawFish();listInv();detail();drawCapa();drawDQ();drawBench()}
CUR=INV.indexOf([...INV].sort((a,b)=>(b.excess||0)-(a.excess||0))[0]);all();
let rt;addEventListener("resize",()=>{clearTimeout(rt);rt=setTimeout(()=>{drawPareto();drawFish();detail()},150)});
</script></body></html>"""
