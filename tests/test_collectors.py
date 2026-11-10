from datetime import date, datetime
from importlib import import_module

from arifnet_core import io

U = import_module("01_collection.utils")
N = import_module("01_collection.collect_news")


def test_parse_id_datetime_keeps_time():
    dt = U.parse_id_datetime("Rabu, 02 Jan 2019 22:15 WIB")
    assert (dt.hour, dt.minute) == (22, 15)


def test_index_progress_resumes_partial_dates(tmp_path, monkeypatch):
    monkeypatch.setattr(N, "RAW", tmp_path)
    monkeypatch.setattr(N, "MANIFEST_INDEX", tmp_path / "manifest_index.csv")
    monkeypatch.setattr(N, "INDEX_DONE", tmp_path / "done.csv")
    (tmp_path / "items").mkdir()
    for page in (1, 2):
        (tmp_path / "items" / N.items_name("kompas", "news", "2019-01-01", page)).write_text("[]")
        io.append_csv(N.MANIFEST_INDEX, N.INDEX_FIELDS, {"source": "kompas", "index": "news", "date": "2019-01-01",
                                                         "page": page, "n_items": 20})
    io.append_csv(N.MANIFEST_INDEX, N.INDEX_FIELDS, {"source": "kompas", "index": "news", "date": "2019-01-02",
                                                     "page": 1, "n_items": 20})   # berkas item hilang → ulang
    io.append_csv(N.INDEX_DONE, N.INDEX_DONE_FIELDS, {"source": "detik", "index": "finance", "date": "2019-01-01",
                                                      "pages": 3, "reason": "empty_page"})
    done, last = N.index_progress()
    assert ("detik", "finance", "2019-01-01") in done
    assert last == {("kompas", "news", "2019-01-01"): 2}


def test_bbm_and_calendar_tables_load():
    B = import_module("01_collection.collect_bbm")
    C = import_module("01_collection.collect_calendar")
    rows = B.build_daily_bbm(date(2022, 9, 1), date(2022, 9, 5))
    assert rows[0]["pertalite_rp"] == 7650 and rows[-1]["pertalite_rp"] == 10000
    cal = C.build_calendar(date(2024, 4, 1), date(2024, 4, 30))
    assert any(r["is_idul_fitri"] for r in cal) and len(cal) == 30
    assert isinstance(datetime.now(), datetime)


class _Resp:
    def __init__(self, status, content=b""):
        self.status_code, self.content = status, content


def test_cmd_index_resumes_after_network_failure(tmp_path, monkeypatch):
    """Halaman 2 gagal (internet putus) → tanggal belum tuntas; run kedua lanjut dari halaman 2, tidak dilewati."""
    import argparse
    monkeypatch.setattr(N, "RAW", tmp_path)
    monkeypatch.setattr(N, "MANIFEST_INDEX", tmp_path / "mi.csv")
    monkeypatch.setattr(N, "INDEX_DONE", tmp_path / "done.csv")
    monkeypatch.setattr(N, "setup_logging", lambda *a, **k: None)
    cfg = {"sources": {"kompas": {"indexes": [{"name": "news", "url": "x?d={date_iso}&p={page}"}], "per_page": 1}},
           "delay_seconds": 0, "retries": 1, "timeout_seconds": 1, "max_pages_per_day": 5}
    monkeypatch.setattr(N, "load_news_config", lambda: (cfg, {"topics": {"t": ["cabai"]}}))
    item = lambda p: {"url": f"https://k/read/2019/01/01/{p}", "title": "harga cabai naik", "channel": "",
                      "time_wib": None, "time_source": "", "index_time_text": ""}
    calls = []
    plan = {1: _Resp(200), 2: None, 3: _Resp(200)}

    class Client:
        def __init__(self, **kw):
            pass

        def get(self, url, label=""):
            page = int(url.split("p=")[1])
            calls.append(page)
            r = plan.get(page, _Resp(200))
            if r is not None and page >= 3:
                r = _Resp(200)
            return r

    def parser(content):
        return [] if calls[-1] >= 3 else [item(calls[-1])]

    monkeypatch.setattr(N, "HTTPClient", Client)
    monkeypatch.setitem(N.INDEX_PARSERS, "kompas", parser)
    args = argparse.Namespace(source="all", dates="2019-01-01", start=None, end=None, max_minutes=None, redo=False)
    assert N.cmd_index(args) == 1                           # belum tuntas
    assert ("kompas", "news", "2019-01-01") not in N.index_progress()[0]
    plan[2] = _Resp(200)
    calls.clear()
    assert N.cmd_index(args) == 0
    assert calls[0] == 2                                    # lanjut dari halaman 2, bukan dari awal
    assert ("kompas", "news", "2019-01-01") in N.index_progress()[0]
