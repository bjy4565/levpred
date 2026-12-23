r"""65개 종목 일봉(2016~, 분할·배당 조정) 수집. 1~3분 소요.

실행: python scripts\collect_daily.py
"""
from datetime import datetime, timezone

import _bootstrap  # noqa: F401

from levpred.config import all_symbols, load_universe
from levpred.data.alpaca_io import collect_daily, make_client

if __name__ == "__main__":
    syms = all_symbols(load_universe())
    print(f"일봉 수집: {len(syms)}개 종목")
    collect_daily(make_client(), syms, datetime(2016, 1, 1, tzinfo=timezone.utc))
    print("완료 → data/raw/daily/")
