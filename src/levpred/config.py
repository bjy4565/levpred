"""설정 로딩: .env 의 API 키와 config/universe.yaml 의 종목 목록."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f".env 에 {name} 값이 없습니다. .env.example 을 참고하세요.")
    return value


@dataclass(frozen=True)
class Underlying:
    key: str
    name: str
    group: str
    proxy: str | None
    bull: str
    bull_lev: int
    bear: str | None
    bear_lev: int | None
    note: str = ""


def load_universe(path: Path | None = None) -> list[Underlying]:
    path = path or ROOT / "config" / "universe.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return [Underlying(**item) for item in raw["underlyings"]]


def all_symbols(universe: list[Underlying]) -> list[str]:
    """수집 대상 전체 티커(프록시 + 상승형 + 하락형 + SPY), 중복 제거."""
    syms: list[str] = ["SPY"]
    for u in universe:
        for s in (u.proxy, u.bull, u.bear):
            if s and s not in syms:
                syms.append(s)
    return syms
