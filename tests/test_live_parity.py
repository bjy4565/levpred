"""학습 데이터셋과 실시간 경로(assemble + 컷오프까지만 있는 봉)가 같은 변수를 만드는지 확인."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from levpred.assemble import build_feature_frame  # noqa: E402
from levpred.config import ROOT  # noqa: E402
from levpred.data.calendar import sessions  # noqa: E402
from levpred.features import DELAY  # noqa: E402
from levpred.labels import load_bars  # noqa: E402

DS = ROOT / "data" / "processed" / "dataset.parquet"
COLS = ["ret_1d", "ret_5d", "gap_now", "ret_since_open", "intra_vol", "first30", "spy_ret_since_open", "rel_gap", "sigma_ref"]


@pytest.mark.skipif(not DS.exists(), reason="dataset 없음")
@pytest.mark.parametrize("day,slot", [("2024-03-12", "h11"), ("2025-04-08", "morning"), ("2025-04-08", "h14")])
def test_live_equals_dataset(day, slot):
    ds = pd.read_parquet(DS)
    ds["session"] = pd.to_datetime(ds["session"])
    ref = ds[(ds["session"] == day) & (ds["slot"] == slot)].set_index("underlying").sort_index()
    sched = ref.iloc[[0]][["slot", "publish", "entry_bar", "exit_bar", "early_close"]].reset_index(drop=True)
    sched.insert(0, "session", pd.Timestamp(day).date())
    cutoff = pd.Timestamp(sched["publish"].iloc[0]) - DELAY
    cache = {}

    def live_bars(sym):   # 실시간처럼: 컷오프 이전에 끝난 봉만 존재
        if sym not in cache:
            b = load_bars(sym)
            b = b[b.index + pd.Timedelta(minutes=5) <= cutoff]
            cache[sym] = b
        return cache[sym]

    got = build_feature_frame(sched, sessions(), live_bars).set_index("underlying").sort_index()
    for c in COLS:
        a, b = ref[c].to_numpy(float), got[c].to_numpy(float)
        assert np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True), (c, np.nanmax(np.abs(a - b)))
