r"""결과 화면(report.html) 생성 — 설치할 것 없이 더블클릭으로 보는 HTML 한 장.

내용: 최근 판정(당일·스윙), 모의 기록 성적, 과거 검증(2020-04~) 수익 곡선·연도별, 기록 무결성.
일일 갱신 마지막 단계에서 자동 생성. 실행: python scripts\make_report.py
"""
import html
import json
from datetime import datetime

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from levpred.config import ROOT
from levpred.live import LIVE, LOG, verify_log
from levpred.swing import SIZE

OUT = ROOT / "data" / "processed"
KOR = {"sp500": "S&P500", "ndx100": "나스닥100", "r2000": "러셀2000", "semi": "반도체", "tech": "기술주", "fang": "FANG+",
       "fin": "금융", "biotech": "바이오", "health": "헬스케어", "indu": "산업재", "defense": "방산", "reit": "리츠",
       "discr": "임의소비재", "energy": "에너지", "oilgas": "석유가스", "goldmin": "금광", "util": "유틸리티",
       "homebld": "주택건설", "ust7_10": "미국채7-10년", "ust20": "미국채20년", "korea": "한국", "china": "중국",
       "em": "신흥국", "europe": "유럽", "india": "인도"}


def esc(x):
    return html.escape(str(x))


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x] if path.exists() else []


def equity(trades, date_col):
    t = trades.sort_values(date_col)
    eq = (1 + t["ret"] * SIZE / 100).cumprod()
    return pd.Series(eq.to_numpy(), index=pd.to_datetime(t[date_col]))


def svg_lines(series: dict, w=760, h=260):
    """여러 수익 곡선(1.0 기준)을 SVG로."""
    allv = pd.concat(series.values())
    x0, x1 = allv.index.min(), allv.index.max()
    y0, y1 = min(allv.min(), 1.0), max(allv.max(), 1.0)
    pad = (y1 - y0) * 0.08 or 0.01
    y0, y1 = y0 - pad, y1 + pad
    X = lambda d: 50 + (d - x0) / (x1 - x0) * (w - 70)
    Y = lambda v: 15 + (y1 - v) / (y1 - y0) * (h - 45)
    colors = ["#2563eb", "#ea580c", "#16a34a"]
    out = [f'<svg viewBox="0 0 {w} {h}" class="chart">']
    for v in np.linspace(y0, y1, 5):
        out.append(f'<line x1="50" x2="{w-20}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                   f'<text x="45" y="{Y(v)+4:.1f}" class="ax" text-anchor="end">{(v-1)*100:+.0f}%</text>')
    for yr in range(x0.year + 1, x1.year + 1):
        d = pd.Timestamp(f"{yr}-01-01")
        out.append(f'<text x="{X(d):.1f}" y="{h-8}" class="ax" text-anchor="middle">{yr}</text>')
    out.append(f'<line x1="50" x2="{w-20}" y1="{Y(1):.1f}" y2="{Y(1):.1f}" class="base"/>')
    for i, (name, s) in enumerate(series.items()):
        pts = " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in s.items())
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="2"/>')
        out.append(f'<text x="{60 + i*230}" y="12" fill="{colors[i]}" class="lg">■ {esc(name)}</text>')
    out.append("</svg>")
    return "".join(out)


def stats(t, date_col):
    eq = equity(t, date_col)
    yrs = max((eq.index.max() - eq.index.min()).days / 365.25, 0.1)
    d = pd.to_datetime(t[date_col])
    yr = t.groupby(d.dt.year)["ret"].apply(lambda r: ((1 + r * SIZE / 100).prod() - 1) * 100)
    return {"거래/년": f"{len(t)/yrs:.0f}", "성공률": f"{(t['ret'] > 0).mean():.1%}", "거래당": f"{t['ret'].mean():+.2f}%",
            "연수익": f"{(eq.iloc[-1] ** (1/yrs) - 1)*100:+.1f}%", "최대낙폭": f"{((eq/eq.cummax())-1).min()*100:.1f}%"}, yr


def read_csv(path):
    try:
        return pd.read_csv(path) if path.exists() else None
    except pd.errors.EmptyDataError:
        return None


def table(rows, cols):
    h = "".join(f"<th>{esc(c)}</th>" for c in cols)
    b = "".join("<tr>" + "".join(f"<td>{esc(r.get(c, ''))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


if __name__ == "__main__":
    sec = []
    meta = json.loads((ROOT / "models" / "live" / "meta.json").read_text(encoding="utf-8"))
    ok, n = verify_log()
    sw_log, sw_ok = LIVE / "swing_log.jsonl", True

    # 1) 최근 판정
    recs = jsonl(LOG)[-8:]
    rows = [{"거래일": r["session"], "슬롯": r["slot"],
             "판정": ", ".join(f"매수 {b['product']}" for b in r["decision"]["buys"]) or "관망",
             "최고 상승확률": max((p["p"] for p in r["preds"]), default=0)} for r in reversed(recs)]
    sw = jsonl(sw_log)
    pos = json.loads((LIVE / "swing_positions.json").read_text(encoding="utf-8")) if (LIVE / "swing_positions.json").exists() else []
    last_sw = sw[-1] if sw else None
    sw_txt = "기록 없음"
    if last_sw:
        acts = [f"매도 {KOR.get(s, s)}" for s in last_sw["sells"]] + [f"매수 {KOR.get(b['underlying'], b['underlying'])}" for b in last_sw["buys"]]
        sw_txt = f"{last_sw['session']}: " + (", ".join(acts) or "신호 없음")
    pos_txt = ", ".join(f"{KOR.get(p['underlying'], p['underlying'])}({p['entry_session']} 매수)" for p in pos) or "없음"
    sec.append(f"<h2>최근 판정</h2><div class='grid2'><div class='card'><h3>당일 매매 (최근 8회)</h3>"
               f"{table(rows, ['거래일','슬롯','판정','최고 상승확률'])}</div>"
               f"<div class='card'><h3>스윙</h3><p>최근 판단 — {esc(sw_txt)}</p><p>현재 보유 — {esc(pos_txt)}</p></div></div>")

    # 2) 모의 기록 성적
    live_rows = []
    f_all = LIVE / "results_all.csv"
    a = read_csv(f_all)
    if a is not None and len(a):
        live_rows.append({"구분": "당일 예측 전체(25종 방향)", "건수": len(a), "적중/성공": f"{a['hit'].mean():.1%}", "기간": f"{a['session'].min()} ~ {a['session'].max()}"})
    f_tr = LIVE / "results_trades.csv"
    b = read_csv(f_tr)
    if b is not None and len(b):
        live_rows.append({"구분": "당일 매수 신호", "건수": len(b), "적중/성공": f"{(b['ret']>0).mean():.1%}", "기간": ""})
    f_sw = LIVE / "swing_results.csv"
    s = read_csv(f_sw)
    if s is not None and len(s):
        d = s[s["status"] == "청산"]
        live_rows.append({"구분": "스윙 청산", "건수": len(d), "적중/성공": f"{(d['ret']>0).mean():.1%}" if len(d) else "-", "기간": ""})
    sec.append("<h2>모의 기록 성적 (실시간)</h2><div class='card'>" +
               (table(live_rows, ["구분", "건수", "적중/성공", "기간"]) if live_rows else "<p>아직 채점된 기록 없음</p>") +
               "<p class='note'>실시간 기록은 주문 없이 판단만 남긴 것. 매일 07:00 실제 결과로 채점.</p></div>")

    # 3) 과거 검증
    sw_bt = pd.read_parquet(ROOT / "results" / "swing_bt_50.parquet")
    sd_bt = pd.read_parquet(ROOT / "results" / "sameday_bt.parquet").rename(columns={"session": "exit"})
    s1, y1 = stats(sw_bt, "exit")
    s2, y2 = stats(sd_bt, "exit")
    curves = svg_lines({"스윙 (반등까지 보유)": equity(sw_bt, "exit"), "당일 매매": equity(sd_bt, "exit")})
    st_rows = [{"전략": "스윙", **s1}, {"전략": "당일 매매", **s2}]
    years = sorted(set(y1.index) | set(y2.index))
    yr_rows = [{"연도": y, "스윙": f"{y1.get(y, 0):+.1f}%", "당일 매매": f"{y2.get(y, 0):+.1f}%"} for y in years]
    sec.append("<h2>과거 검증 (2020-04 ~, 그 시점 이전 데이터만으로 판단)</h2><div class='card'>" + curves +
               table(st_rows, ["전략", "거래/년", "성공률", "거래당", "연수익", "최대낙폭"]) +
               "<h3>연도별 수익</h3>" + table(yr_rows, ["연도", "스윙", "당일 매매"]) +
               "<p class='note'>수익은 전략 자금 기준, 1회 투자 10%, 3배 상품, 왕복 비용 0.25% 차감. 과거 결과는 미래를 보장하지 않음.</p></div>")

    # 4) 무결성
    sec.append(f"<h2>기록 무결성</h2><div class='card'><p>당일 예측 기록 해시 체인: <b>{'정상' if ok else '손상'}</b> ({n}건)</p>"
               f"<p>스윙 기록: {len(sw)}건 · 모델 지문 {esc(meta['model_hash'])} · 학습 데이터 마지막 거래일 {esc(meta['data_last_session'])}</p></div>")

    css = """body{font-family:'Malgun Gothic',sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#1f2937;background:#f8fafc}
h1{font-size:22px}h2{font-size:17px;margin-top:28px}h3{font-size:14px;margin:4px 0 8px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:14px 16px;margin:8px 0}
.grid2{display:grid;grid-template-columns:1.4fr 1fr;gap:12px}table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}
th,td{border-bottom:1px solid #eef0f3;padding:5px 8px;text-align:left}th{background:#f3f4f6}
.note{font-size:12px;color:#6b7280}.chart{width:100%;height:auto}.grid{stroke:#eef0f3}.base{stroke:#9ca3af;stroke-dasharray:4}
.ax{font-size:11px;fill:#6b7280}.lg{font-size:12px;font-weight:bold}"""
    page = (f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>졸작 레버리지 ETF 예측 결과</title><style>{css}</style></head>"
            f"<body><h1>레버리지 ETF 예측 — 결과 화면</h1><p class='note'>생성 {datetime.now():%Y-%m-%d %H:%M} · 매일 07:00 자동 갱신</p>"
            + "".join(sec) + "</body></html>")
    (ROOT / "report.html").write_text(page, encoding="utf-8")
    print("결과 화면 생성: report.html")
