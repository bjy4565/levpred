r"""5분봉 수집(장전·장후 포함). 동시 4개 요청, 예상 10~25분.

- 기초자산 1배 프록시와 SPY: 2016년부터 (학습·라벨용)
- 레버리지 상품: 2021년부터 (스프레드·괴리율·비용 추정용이라 짧아도 충분)
끊겨도 다시 실행하면 받은 연도는 건너뛰고 이어서 받는다.
실행: python scripts\\collect_minute.py
"""
import _bootstrap  # noqa: F401

from levpred.config import load_universe
from levpred.data.alpaca_io import collect_minute, make_client

if __name__ == "__main__":
    universe = load_universe()
    start_years: dict[str, int] = {"SPY": 2016}
    for u in universe:
        if u.proxy:
            start_years.setdefault(u.proxy, 2016)
        else:  # 프록시 없는 기초자산(FANG+)은 상품 가격을 역산하므로 상품을 길게 받음
            for s in (u.bull, u.bear):
                if s:
                    start_years[s] = 2016
        for s in (u.bull, u.bear):
            if s:
                start_years.setdefault(s, 2021)
    print(f"5분봉 수집: {len(start_years)}개 종목")
    collect_minute(make_client(), start_years, workers=2)
    print("완료 → data/raw/bars5m/")
