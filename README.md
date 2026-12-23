# 레버리지·인버스 ETF 당일 방향·수익률 예측 (졸업작품)

계획서: https://claude.ai/artifact/UxrKHfAywK6eooLitiwYia

## 처음 설정 (Windows, 이 폴더에서 명령 프롬프트 실행)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
`.env` 를 메모장으로 열어 Alpaca 키를 채운 뒤:
```
python scripts\check_alpaca.py
```

## 폴더 구조
- `config/universe.yaml` 기초자산 25개, 상승형·하락형, 1배 프록시
- `src/levpred/` 패키지 코드
- `scripts/` 실행 스크립트
- `tests/` pytest
- `data/` 수집 데이터(Git 제외)


## 실전(모의 기록) 운영
1. 매일 한 번(한국시간 오전 7시 이후 아무 때나): `run_daily_update.bat` 더블클릭 → 데이터 갱신·재학습·전날 대조
2. 밤에 슬롯 시각이 지나면 `run_predict.bat` 더블클릭 → 매수/관망 표시, 자동 기록
   - morning: 장 시작 전 아무 때나(진입 = 개장) · preopen: 23:00(서머타임 22:00) 이후
   - h10~h15: 매 정시(서머타임 1시간 빠름) 이후 5분 안
3. 기록 `data/live/predictions.jsonl`은 해시 체인 — 수정하면 대조 단계에서 '손상'으로 표시됨
