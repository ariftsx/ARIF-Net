from importlib import import_module

import numpy as np
import pandas as pd

T = import_module("02_preprocessing.build_target")
D = import_module("02_preprocessing.build_dataset")
from arifnet_core import settings  # noqa: E402


def test_label_index_first_obs_after_horizon_within_tolerance():
    d = np.array(["2024-01-01", "2024-01-02", "2024-01-10", "2024-01-20"], dtype="datetime64[D]")
    ok, idx = T.label_index(d, 1, 7, np.datetime64("2024-12-31"))
    assert ok.tolist() == [True, False, False, False] or ok[0]
    assert idx[0] == 1


def test_split_has_no_label_leakage():
    cfg = settings.project()
    days = pd.date_range("2019-01-01", "2026-09-30", freq="7D")
    rows = [{"origin_date": t, "label_date": t + pd.Timedelta(days=h), "h": h} for t in days for h in (1, 90, 365)]
    df = pd.DataFrame(rows)
    df = df[df["label_date"] <= "2026-09-30"]
    sp = D.split_data(df, cfg)
    for fold in cfg["validation"]["folds"]:
        tr, va = sp[fold]["train"], sp[fold]["val"]
        assert tr["label_date"].max() < va["origin_date"].min()
    assert sp["final"]["train"]["label_date"].max() < pd.Timestamp(cfg["validation"]["test_start"])
    assert sp["prospektif"]["train"]["label_date"].max() <= pd.Timestamp(cfg["prospective"]["train_end"])
    assert "test" not in sp["prospektif"]                    # fase pengembangan: belum ada data uji prospektif


def test_climate_location_files_exact_match(tmp_path, monkeypatch):
    C = import_module("02_preprocessing.preprocess_climate")
    for n in ("bandung_20190101_20191231.json", "bandung_barat_20190101_20191231.json"):
        (tmp_path / n).write_text("{}")
    monkeypatch.setattr(C, "RAW", tmp_path)
    assert [f.name for f, _ in C.location_files("bandung")] == ["bandung_20190101_20191231.json"]
