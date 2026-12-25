# 📈 RAG Stock Analysis

> RAG 기반 투자·재무 분석 및 주가 예측 리포트 생성 시스템
> AI 에이전트 333 부트캠프 1기 4조 팀 프로젝트 (2026.12.07 ~ 12.27)

## 🎯 프로젝트 소개

기업의 재무 데이터와 뉴스·공시 문서를 RAG로 검색하고, AI 에이전트가 이를 분석해 **주가 예측치와 투자 분석 리포트**를 생성합니다.

## 🛠 기술 스택

| 구분 | 기술 |
|---|---|
| Backend | Python, FastAPI |
| Frontend | (Next.js / React 중 결정 예정) |
| AI / RAG | (LLM, 임베딩 모델, 벡터 DB 결정 예정) |
| Database | (결정 예정) |

## 📁 폴더 구조

```
rag-stock-analysis/
├── backend/    # FastAPI 서버, 에이전트, RAG 파이프라인
├── frontend/   # 웹 화면 (리포트 조회)
├── factor_agent/  # 자료 수집·정형화, 재무 에이전트 (예측 모델 입력용 일별 숫자) → factor_agent/README.md
└── docs/       # 기획, 설계 문서
```

## 🚀 시작하기

```bash
git clone https://github.com/agent-333/rag-stock-analysis.git
cd rag-stock-analysis
cp backend/.env.example backend/.env   # 본인 API 키 입력
```

### 아침 시황 리포트 만들기

처음 한 번 `cd backend`에서 가상환경을 만들고(`python -m venv .venv`, `.venv/bin/pip install -r requirements.txt`), [로컬 DB](docs/local-db.md)를 준비합니다. 그다음부터는 한 줄입니다.

```bash
cd backend
.venv/bin/python -m app.daily              # 오늘 (아침 8시 넘어서): 자료 수집 → 예측 읽기 → 리포트 → HTML
.venv/bin/python -m app.daily 2026-12-01   # 지난 날짜
.venv/bin/python -m app.daily 2026-12-28   # 다음 평일 미리보기 (평일은 저녁 7시부터, 주말은 언제나). DB 에는 저장하지 않음
```

결과는 `backend/output/`에 HTML로 저장됩니다. 리포트를 새로 쓸 때만 Claude 요금이 들고, 이미 만든 날짜는 DB에서 꺼냅니다.

### 화면으로 보기

서버와 화면을 터미널 두 개에서 따로 켭니다 (윈도우는 `.venv/bin/` 대신 `.venv\Scripts\`).

```bash
cd backend && .venv/bin/uvicorn app.main:app      # 서버 (8000번)
python3 -m http.server 3000 -d frontend           # 화면 (레포 맨 위 폴더에서, 3000번)
```

브라우저에서 `http://localhost:3000/report-test/` 를 엽니다. 날짜를 고르면 종가, 예측 범위 그래프, 시장 그래프, 리포트가 한 화면에 나옵니다. 아직 리포트가 없는 날짜는 숫자와 그래프만 나오고, **리포트 만들기**를 눌러야 AI 요금이 듭니다. 발표나 방송에서는 **크게 보기**를 누르면 한 가지씩 크게 나오고, 왼쪽 메뉴나 ← → 키로 넘깁니다.
설치 없이 보기만 하려면 https://rag-stock-analysis.vercel.app 을 엽니다 (12/1 리포트 저장본).

## 🤝 협업 규칙

- `main` 직접 push 금지 → 브랜치 생성 후 PR
- 브랜치 이름: `feat/기능`, `fix/버그`, `docs/문서`, `chore/설정`
- 커밋 메시지: `feat:` `fix:` `docs:` `refactor:` `chore:` 로 시작
- PR은 팀원 1명 승인 후 Squash merge
- ⚠️ API 키는 `.env`에만 저장, 절대 커밋 금지

## 👥 Team — AI 에이전트 333 부트캠프 1기 4조

| 이름 | GitHub | 역할 |
|---|---|---|
| 손용주 | [@yjson-dev](https://github.com/yjson-dev) | 팀장 / 예측모델 |
| 김영환 | [@y0000h](https://github.com/y0000h) | 분석리포트 / GitHub 관리 |
| 손정헌 | [@bluewak](https://github.com/bluewak) | 예측모델 |
| 박진호 | [@nno-name](https://github.com/nno-name) | 분석리포트 |

## 📄 License

[MIT](./LICENSE)

Copyright (c) 2026 agent-333 4조 (김영환, 손용주, 손정헌, 박진호)