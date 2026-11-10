from arifnet_core import io


def test_atomic_write_and_replace(tmp_path):
    p = tmp_path / "a" / "x.json"
    io.save_json(p, {"a": 1})
    io.save_json(p, {"a": 2})
    assert io.load_json(p) == {"a": 2}
    assert not list(p.parent.glob(".*.tmp"))


def test_append_csv_recovers_truncated_line(tmp_path):
    p = tmp_path / "m.csv"
    f = ["id", "check"]
    io.append_csv(p, f, {"id": "1", "check": "OK"})
    with p.open("a", encoding="utf-8") as fh:               # mati listrik di tengah baris
        fh.write("2,O")
    io.append_csv(p, f, {"id": "3", "check": "OK"})
    rows = list(io.read_csv_rows(p, required=("id",)))
    ids = [r["id"] for r in rows]
    assert ids[0] == "1" and ids[-1] == "3"
    assert all(r["check"] in ("OK", "O") for r in rows)


def test_read_csv_rows_skips_short_rows(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("a,b,c\n1,2,3\n4,5\n6,7,8\n", encoding="utf-8")
    assert [r["a"] for r in io.read_csv_rows(p)] == ["1", "6"]


def test_write_new_never_overwrites(tmp_path):
    a = io.write_new(tmp_path / "r.json", b"1")
    b = io.write_new(tmp_path / "r.json", b"2")
    assert a != b and a.read_bytes() == b"1" and b.read_bytes() == b"2"
