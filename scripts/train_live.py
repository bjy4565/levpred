r"""실전용 모델 학습(매일 장 마감 후). 전체 기간으로 학습하고 판정 기준값을 함께 저장.

저장(models/live/):
  logit.pkl     종목 방향 로지스틱(거시 제외) + 표준화기 + 변수 목록
  market.txt    S&P500 방향 LightGBM, market_cols.json
  meta.json     학습일, 데이터 마지막 거래일, beta, 확신 문턱값, 변동성 문턱값, 모델 지문(hash)
실행: python scripts\train_live.py
"""
import hashlib
import json
import pickle
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import _bootstrap  # noqa: F401
from run_baselines import CAT, design
from run_v2 import P, market_table

from levpred.config import ROOT
from levpred.evaluate import feature_columns, load_dataset
from levpred.macro_features import MACRO

OUT = ROOT / "data" / "processed"
MD = ROOT / "models" / "live"
COVER = 0.05          # 확신 상위 5%
VOL_Q = 0.50          # 변동성 상위 50%


def oos_conf_threshold():
    f = sorted((OUT / "wf_cache" / "recency" / "nomacro").glob("*.parquet"))
    if not f:   # 클라우드 등 과거 검증 캐시가 없을 때: 고정값(config/live_params.json)
        cfg = json.loads((ROOT / "config" / "live_params.json").read_text(encoding="utf-8"))
        return float(cfg["conf_threshold"]), 0
    p = pd.concat(pd.read_parquet(x, columns=["p"]) for x in f)["p"]
    return float((p - 0.5).abs().quantile(1 - COVER)), len(p)


if __name__ == "__main__":
    MD.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(OUT / "dataset_v2.parquet")
    num = [c for c in feature_columns(ds) if c not in CAT + ["up"] + MACRO]
    X, sc = design(ds, num)
    lr = LogisticRegression(C=0.05, max_iter=300).fit(X, ds["up"])
    with open(MD / "logit.pkl", "wb") as f:
        pickle.dump({"model": lr, "scaler": sc, "num": num, "columns": list(X.columns)}, f)
    print(f"로지스틱 학습: {len(ds):,}행, 변수 {X.shape[1]}개")

    ds2 = ds.replace([np.inf, -np.inf], np.nan)
    mk, mk_cols = market_table(ds2)
    gm = lgb.train({**P, "objective": "binary"}, lgb.Dataset(mk[mk_cols], mk["spy_up"]), 150)
    (MD / "market.txt").write_text(gm.model_to_string(), encoding="utf-8")   # LightGBM 파일 저장은 한글 경로 불가
    (MD / "market_cols.json").write_text(json.dumps(mk_cols), encoding="utf-8")
    print(f"시장 모델 학습: {len(mk):,}개 (거래일×슬롯)")

    spx = ds[ds["underlying"] == "sp500"][["session", "slot", "x"]].rename(columns={"x": "xs"})
    b = ds[["session", "slot", "underlying", "x"]].merge(spx, on=["session", "slot"])
    beta = b.groupby("underlying").apply(lambda g: np.cov(g["x"], g["xs"])[0, 1] / g["xs"].var(),
                                         include_groups=False).clip(-3, 3)
    vol = ds[ds["underlying"] == "sp500"].drop_duplicates("session")["spy_vol_20d"].dropna()
    conf_thr, n_oos = oos_conf_threshold()
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_last_session": str(ds["session"].max().date()),
        "rows": int(len(ds)),
        "beta": {k: round(float(v), 4) for k, v in beta.items()},
        "conf_threshold": round(conf_thr, 6), "conf_cover": COVER, "conf_oos_n": n_oos,
        "vol_threshold": round(float(vol.quantile(1 - VOL_Q)), 6), "vol_q": VOL_Q,
        "rules": {"direction": "bull_only", "max_per_day": 2, "stop_underlying_pct": 3.0, "cost_roundtrip_pct": 0.25},
    }
    h = hashlib.sha256()
    for name in ["logit.pkl", "market.txt"]:
        h.update((MD / name).read_bytes())
    meta["model_hash"] = h.hexdigest()[:16]
    (MD / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장 완료: 데이터 마지막 {meta['data_last_session']}, 확신 문턱 |p−0.5|≥{conf_thr:.4f}, "
          f"변동성 문턱 {meta['vol_threshold']:.3f}, 모델 지문 {meta['model_hash']}")
