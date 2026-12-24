from app.ingest.us_news import parse_row

ROW = {"url": "https://www.cnbc.com/a", "title": "Fed <b>holds</b>", "content": "x" * 2000, "score": 0.7,
       "published_at": "2026-07-08T18:00:53+00:00"}


def test_parse_row():
    r = parse_row(ROW)
    assert (r["press"], r["title"], len(r["summary"]), r["published_ts"]) == ("cnbc.com", "Fed holds", 800, "2026-07-09T03:00:53+09:00")


def test_date_only_counts_as_end_of_us_day():
    assert parse_row(ROW | {"published_at": "2026-07-08T00:00:00+00:00"})["published_ts"] == "2026-07-09T14:00:00+09:00"


def test_low_score_and_social_are_dropped():
    assert parse_row(ROW | {"score": 0.1}) is None
    assert parse_row(ROW | {"url": "https://www.facebook.com/p"}) is None
