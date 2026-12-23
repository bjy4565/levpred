r"""거시 지표(FRED 6개, ECOS 원/달러) 수집. 1분 이내. 실행: python scripts\collect_macro.py"""
import _bootstrap  # noqa: F401

from levpred.data.macro import collect_all

if __name__ == "__main__":
    collect_all()
    print("완료 → data/raw/macro/")
