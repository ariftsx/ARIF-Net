import sys

import run_all


def test_stage_retry_then_done(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "STATE_FILE", tmp_path / "s.json")
    monkeypatch.setattr(run_all.settings, "LOGS", tmp_path)
    monkeypatch.setattr(run_all.time, "sleep", lambda *_: None)
    flag = tmp_path / "flag"
    code = f"import pathlib,sys; p=pathlib.Path(r'{flag}'); ok=p.exists(); p.touch(); sys.exit(0 if ok else 1)"
    st = run_all.Stage("demo", "demo", [[sys.executable, "-u", "-X", "utf8", "-c", code]], attempts=3)
    state = {"stages": {}}
    assert run_all.execute(st, state, {}, None)
    assert state["stages"]["demo"]["status"] == "done" and state["stages"]["demo"]["attempts"] == 2


def test_stage_fails_after_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(run_all, "STATE_FILE", tmp_path / "s.json")
    monkeypatch.setattr(run_all.settings, "LOGS", tmp_path)
    monkeypatch.setattr(run_all.time, "sleep", lambda *_: None)
    st = run_all.Stage("bad", "bad", [[sys.executable, "-u", "-X", "utf8", "-c", "raise SystemExit(2)"]], attempts=2)
    state = {"stages": {}}
    assert not run_all.execute(st, state, {}, None)
    assert state["stages"]["bad"]["status"] == "failed"


def test_stage_order_is_protocol_order():
    names = [s.name for s in run_all.dev_stages()]
    assert names.index("collect_pihps") < names.index("preprocess_dataset") < names.index("train_search_ridge")
    assert names.index("train_ablate_arifnet") < names.index("register_prospective") < names.index("fit_final_arifnet")
    assert not any(n.startswith("p_") for n in names)       # fase pengembangan tidak menyentuh data prospektif
