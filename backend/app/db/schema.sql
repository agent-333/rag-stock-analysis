-- 시황 리포트 RAG DB 설계 (docs/rag-report-design.md 4장)
-- 적용 방법(로컬 PostgreSQL 18 + pgvector): docs/local-db.md 참고. psql -d rag_stock -f backend/app/db/schema.sql
-- 여러 번 실행해도 안전합니다 (if not exists / create or replace).

create extension if not exists vector with schema extensions;

-- ① 정형 데이터 (숫자 시계열) -------------------------------------------

-- 어떤 시계열인지 (예: fred:SP500, ecos:usdkrw)
create table if not exists series (
  series_key text primary key,
  source     text not null,
  name       text not null,
  unit       text,
  freq       text
);

-- 날짜별 값. available_at = 시장에 공개되어 알 수 있게 된 날 (미래 정보 차단용)
create table if not exists observations (
  series_key   text not null references series(series_key) on delete cascade,
  date         date not null,
  value        double precision,
  available_at date not null,
  primary key (series_key, date)
);
create index if not exists observations_available_idx on observations (series_key, available_at);

-- ② 비정형 데이터 (리포트·공시 문서) --------------------------------------

-- 문서 1개 = 1행
create table if not exists documents (
  doc_id       text primary key,          -- 예: hankyung:646271
  source       text not null,             -- hankyung / kirs / dart
  category     text,                      -- 시장·경제·산업·파생·기업
  published_at date not null,
  title        text not null,
  broker       text,
  company      text,
  file_path    text,                      -- DATA_DIR 기준 상대 경로
  meta         jsonb not null default '{}'
);

-- 문서를 500~800자로 자른 조각 = 검색 단위
create table if not exists chunks (
  id           bigint generated always as identity primary key,
  doc_id       text not null references documents(doc_id) on delete cascade,
  chunk_idx    int  not null,
  content      text not null,             -- 원문 조각 (LLM에 그대로 보여줌)
  embedding    extensions.halfvec(1024),  -- BGE-M3 벡터 (의미 검색용)
  published_at date not null,
  category     text,
  -- 키워드 검색 색인. 파이썬에서 Kiwi로 형태소를 뽑아 to_tsvector('simple', ...)로 넣음
  -- (형태소 텍스트는 따로 저장하지 않음 → 용량 절약)
  fts          tsvector not null,
  unique (doc_id, chunk_idx)
);
create index if not exists chunks_fts_idx on chunks using gin (fts);
create index if not exists chunks_published_idx on chunks (published_at);
-- shortcut: 벡터 인덱스(HNSW) 없이 전부 비교(정확 검색). as_of 필터가 정확하고 로컬에서 0.1초대.
--           조각이 10만 개를 넘어 검색이 1초 이상 걸리면 HNSW 인덱스 추가.

-- DART 공시 목록 (원문 없이 제목만). 접수일 당일 공개되므로 rcept_dt 가 곧 available_at.
-- 상장사(코스피 Y·코스닥 K)만, 임원 지분 보고 같은 반복 공시는 빼고 넣음 (app/ingest/dart.py)
create table if not exists filings (
  rcept_no   text primary key,   -- DART 접수번호
  rcept_dt   date not null,      -- 접수일
  corp_name  text not null,
  stock_code text,
  market     text not null,      -- Y 코스피 / K 코스닥
  report_nm  text not null       -- 공시 제목
);
create index if not exists filings_dt_idx on filings (rcept_dt);

-- 상장사 재무제표 핵심 계정 (app/ingest/financials.py). 전체 계정은 드라이브 dart_fs_정리본.zip 에 있음
-- as_of 기준으로 쓸 때: where available_at <= as_of
create table if not exists financials (
  stock_code   text not null,
  corp_name    text not null,
  bsns_year    int  not null,
  period       text not null,             -- 1Q / H1 / 3Q / FY
  item         text not null,             -- revenue, operating_income, net_income, assets ...
  fs_div       text not null,             -- CFS 연결 / OFS 별도(연결이 없는 회사)
  currency     text not null,             -- 대부분 KRW, 일부 USD
  amount       double precision,          -- 재무상태표: 기말 잔액 / 손익·현금흐름·감가상각비: 연초부터 누계
  amount_3m    double precision,          -- 손익계산서 분기 3개월 값 (FY 와 다른 표는 비어 있음)
  rcept_no     text not null,             -- 값을 가져온 공시(정정본일 수 있음)
  available_at date not null,             -- 최초 접수일 다음 날 (미래 정보 차단용)
  revised      boolean not null,          -- true = 나중에 나온 정정본의 값 (과거 시험 때 주의)
  primary key (stock_code, bsns_year, period, item)
);

-- 만든 리포트 저장 (같은 기준일은 다시 만들지 않음 → Claude 요금 절약, 백테스트 결과 보관)
create table if not exists reports (
  as_of      date primary key,
  body       jsonb not null,
  created_at timestamptz not null default now()
);

-- 나중에 클라우드(Supabase 등)로 옮길 때 공개 API로 못 읽게 막아 둠. 로컬에서는 영향 없음.
alter table series       enable row level security;
alter table observations enable row level security;
alter table documents    enable row level security;
alter table chunks       enable row level security;
alter table filings      enable row level security;
alter table financials   enable row level security;
alter table reports      enable row level security;

-- ③ 하이브리드 검색 ---------------------------------------------------
-- 키워드 검색 순위 + 의미 검색 순위를 RRF로 합칩니다.
-- 두 검색 모두 published_at <= as_of 인 문서만 봅니다 (미래 문서 차단).
-- query_text 는 파이썬에서 Kiwi로 형태소 분리한 질문을 넘깁니다.
create or replace function hybrid_search(
  query_text       text,
  query_embedding  extensions.halfvec(1024),
  as_of            date,
  match_count      int     default 10,
  categories       text[]  default null,
  full_text_weight float   default 1,
  semantic_weight  float   default 1,
  rrf_k            int     default 50
)
returns table (
  id bigint, doc_id text, title text, broker text, category text,
  published_at date, content text, score double precision
)
language sql stable
set search_path = public, extensions
as $$
with terms as (
  -- 질문 단어마다 드문 단어일수록 큰 점수(IDF)를 줌. 이게 없으면 '코스피'가 여러 번 나오는 ETF 목록 표가 1등이 됨
  select to_tsquery('simple', quote_literal(lex)) as tq,
         ln(1 + (tot.n - df.n + 0.5) / (df.n + 0.5)) as idf
  from unnest(tsvector_to_array(to_tsvector('simple', query_text))) as lex,
       lateral (select count(*) as n from chunks c where c.fts @@ to_tsquery('simple', quote_literal(lex))) df,
       (select count(*) as n from chunks) tot
  where df.n > 0
),
full_text as (
  -- 조각에 들어 있는 질문 단어들의 점수 합. 같은 점수면 최근 문서 먼저
  select c.id, row_number() over (order by sum(t.idf) desc, c.published_at desc, c.id) as rank_ix
  from terms t
  join chunks c on c.fts @@ t.tq
  where c.published_at <= as_of
    and (categories is null or c.category = any(categories))
  group by c.id, c.published_at
  order by rank_ix
  limit least(match_count, 30) * 2
),
semantic as (
  select c.id, row_number() over (order by c.embedding <#> query_embedding) as rank_ix
  from chunks c
  where c.embedding is not null
    and c.published_at <= as_of
    and (categories is null or c.category = any(categories))
  order by rank_ix
  limit least(match_count, 30) * 2
)
select c.id, c.doc_id, d.title, d.broker, c.category, c.published_at, c.content,
       coalesce(1.0 / (rrf_k + f.rank_ix), 0.0) * full_text_weight
     + coalesce(1.0 / (rrf_k + s.rank_ix), 0.0) * semantic_weight as score
from full_text f
full outer join semantic s on f.id = s.id
join chunks c on c.id = coalesce(f.id, s.id)
join documents d on d.doc_id = c.doc_id
order by score desc
limit least(match_count, 30);
$$;
