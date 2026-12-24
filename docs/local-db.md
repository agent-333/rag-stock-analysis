# 로컬 DB 쓰는 법 (12/14 멘토링 결정)

Supabase 무료(500MB) 대신 **각자 컴퓨터의 PostgreSQL 18 + pgvector**를 씁니다.
검색이 27초 → 0.1초로 빨라졌고 용량 걱정이 없습니다. 나중에 배포할 때 클라우드(AWS·GCP·Supabase)로 옮깁니다.

## 누가 무엇을

- **데이터 적재(쓰기)는 영환 한 명**이 합니다. 여러 명이 따로 넣으면 DB 내용이 서로 달라집니다.
- 다른 팀원은 공유 드라이브에 올라온 **DB 백업 파일(.dump)을 받아 복원**해서 똑같은 DB를 씁니다.
  DB 폴더 자체는 드라이브로 공유하면 깨지므로 꼭 백업 파일로 주고받습니다.
- 백업 파일 위치: 공유 드라이브 `DB백업/rag_stock_YYYYMMDD.dump` (새 파일이 올라오면 디스코드에 알림)

## 처음 한 번: 설치 (맥)

```bash
brew install postgresql@18 pgvector
brew services start postgresql@18          # 컴퓨터 켤 때마다 자동 실행
export PATH="/opt/homebrew/opt/postgresql@18/bin:$PATH"   # ~/.zshrc 에도 넣어 두기

createdb rag_stock
psql -d rag_stock -c 'create schema extensions; create extension vector with schema extensions;'
psql -d rag_stock -c 'alter database rag_stock set search_path = "$user", public, extensions;'
```

pgvector 는 Homebrew 에서 PostgreSQL 18·19용만 나오므로 **꼭 18**을 설치합니다. 윈도우를 쓰면 영환에게 말해 주세요.

## 백업 파일로 복원 (새 백업이 올 때마다)

```bash
pg_restore -d rag_stock --no-owner --no-privileges -j 4 "받은파일경로/rag_stock_YYYYMMDD.dump"
```

- `schema "public" already exists` 오류 1개는 정상입니다.
- 이미 복원한 적이 있으면 먼저 비우고 다시: `dropdb rag_stock && createdb rag_stock` 후 위 "처음 한 번"의 `psql` 두 줄부터.

## backend/.env

```
DATABASE_URL=postgresql://내사용자이름@localhost:5432/rag_stock   # 내사용자이름 = 터미널에서 whoami
DATA_DIR=구글 드라이브 데스크톱 앱이 동기화한 공유 폴더 경로
```

`documents.file_path` 는 `DATA_DIR` 기준 상대 경로라서, 각자 드라이브 위치가 달라도 같은 코드가 돌아갑니다.

## 잘 됐는지 확인

```bash
psql -d rag_stock -c 'select count(*) from chunks'          # 백업 날짜 기준 개수 (12/15: 39,646)
cd backend && .venv/bin/python -m app.rag.search "외국인 반도체 순매도" 2026-11-30   # 1초 안에 결과
```

## DB에 넣는 명령 (영환)

`backend` 폴더에서 실행합니다. 모두 여러 번 실행해도 안전합니다.

| 자료 | 명령 | 들어가는 곳 |
|---|---|---|
| 매일 뉴스 | `.venv/bin/python -m app.ingest.news` (매일 07:50, 18:00 자동 실행) | `documents`, `chunks` |
| 지난 뉴스 | `.venv/bin/python -m app.ingest.news --since 날짜 --until 날짜` | `documents`, `chunks` |
| 미국 시황 기사 (Tavily) | `.venv/bin/python -m app.ingest.us_news` | `documents`, `chunks` |
| 상장사 재무제표 핵심 계정 14개 | `.venv/bin/python -m app.ingest.financials` | `financials` |

`financials` 는 처음 한 번 `psql -d rag_stock -f backend/app/db/schema.sql` 로 표를 만든 뒤 씁니다.
`amount` 는 재무상태표면 기말 잔액, 손익·현금흐름이면 연초부터의 누계입니다. 분기 3개월 손익은 `amount_3m` 을 씁니다.
과거 날짜로 시험할 때는 `available_at <= 기준일` 로 자르고, `revised = true`(나중에 정정된 값)를 주의합니다.

## 백업 만들기 (영환)

```bash
pg_dump -d rag_stock -Fc --no-owner --no-privileges -n public -f ~/rag_stock_backup/rag_stock_$(date +%Y%m%d).dump
```

만든 파일을 공유 드라이브 `DB백업/` 에 올리고 디스코드에 알립니다.
