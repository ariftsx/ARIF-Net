r"""
ARIF-Net -- RUN ALL: seluruh pipeline berurutan, tahan gangguan, dapat dilanjutkan.

    python run_all.py                 jalankan/lanjutkan fase pengembangan (collection -> ... -> retraining final)
    python run_all.py --status        lihat status setiap tahap
    python run_all.py --prospective   fase uji prospektif (hanya sesudah tanggal cutoff + jeda publikasi)
    python run_all.py --only train_search_gru        jalankan satu tahap
    python run_all.py --from preprocess_target        mulai ulang dari tahap tertentu (tahap sesudahnya diulang)
    python run_all.py --clean         hapus data/, results/, logs/, state/ (konfirmasi), untuk run bersih

Jaminan:
  * Urutan tahap tetap; tahap berikutnya hanya berjalan bila tahap sebelumnya lulus DAN keluarannya terverifikasi
    (mis. collection dicek kelengkapannya per chunk/tanggal/artikel). Tidak ada tahap yang dilewati diam-diam.
  * Status tersimpan atomik di state/run_all.json. Bila komputer mati, internet putus, atau proses dihentikan,
    jalankan perintah yang sama lagi: tahap selesai dilewati, tahap yang terputus dilanjutkan dari checkpoint
    internalnya (manifest collection, cache sentimen, partial search/validasi, checkpoint epoch).
  * Tahap gagal diulang otomatis dengan jeda membesar; bila tetap gagal, orkestrator berhenti dengan pesan jelas.
  * Selama berjalan, komputer dicegah masuk sleep (Windows/macOS). Satu orkestrator per repo (kunci proses).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from arifnet_core import settings  # noqa: E402
from arifnet_core.io import atomic_write_text, load_json  # noqa: E402
from arifnet_core.system import ProcessLock, keep_awake  # noqa: E402

STATE_FILE = settings.STATE / "run_all.json"
LOCK_FILE = settings.STATE / "run_all.lock"
PY = [sys.executable, "-u", "-X", "utf8"]
BASELINES = ("persistence", "arima", "ridge", "svr", "rf", "xgb", "lgbm",
             "lstm", "gru", "bilstm", "dialstm", "tft", "tcn_xgb")
PUBLICATION_LAG_DAYS = 3        # PIHPS & Open-Meteo: data hari t umumnya lengkap beberapa hari kemudian


def m(*args: str) -> list[str]:
    return PY + ["-m", *args]


@dataclass
class Stage:
    name: str
    title: str
    cmds: list[list[str]]
    check: list[str] | None = None            # perintah verifikasi keluaran (exit 0 = lulus)
    outputs: list[str] = field(default_factory=list)   # berkas yang wajib ada
    attempts: int = 3
    repeat_until_ok: bool = False             # perintah diulang (mis. scraping panjang) sampai check lulus
    done_if: object = None                    # fungsi() -> bool: keluaran final sudah ada (tahap sekali-buka)


def opened_finished(rel: str):
    def check() -> bool:
        info = load_json(ROOT / rel, default=None)
        return bool(info and info.get("finished_utc"))
    return check


def exists(rel: str):
    return lambda: (ROOT / rel).exists()


def dev_stages() -> list[Stage]:
    f = "data/final/"
    st = [
        Stage("env_check", "Cek lingkungan & dependensi", [m("arifnet_core.doctor")]),
        Stage("collect_bbm", "Collection BBM", [m("01_collection.collect_bbm")], outputs=["data/raw/bbm/bbm_prices.csv"]),
        Stage("collect_calendar", "Collection kalender", [m("01_collection.collect_calendar")],
              outputs=["data/raw/calendar/calendar.csv"]),
        Stage("collect_pihps", "Collection harga PIHPS", [m("01_collection.collect_pihps", "full")],
              check=m("01_collection.collect_pihps", "verify"), attempts=10, repeat_until_ok=True),
        Stage("collect_climate", "Collection iklim Open-Meteo", [m("01_collection.collect_climate")],
              check=m("01_collection.collect_climate", "--verify"), attempts=10, repeat_until_ok=True),
        Stage("collect_news_index", "Collection indeks berita", [m("01_collection.collect_news", "index")],
              attempts=20, repeat_until_ok=True),
        Stage("collect_news_articles", "Collection isi berita", [m("01_collection.collect_news", "articles")],
              attempts=20, repeat_until_ok=True),
        Stage("collect_news_normalize", "Normalisasi berita", [m("01_collection.collect_news", "normalize")],
              check=m("01_collection.collect_news", "verify"),
              outputs=["data/processed/news/articles_relevant.csv"]),
        Stage("sentiment_model", "Unduh model IndoBERT", [m("02_preprocessing.sentiment", "download")], attempts=5),
        Stage("preprocess_pihps", "Preprocess PIHPS", [m("02_preprocessing.preprocess_pihps")],
              outputs=["data/processed/pihps/prices_combined.csv"]),
        Stage("preprocess_news", "Sentimen IndoBERT + fitur berita harian", [m("02_preprocessing.preprocess_news")],
              outputs=["data/processed/news/news_features.csv"], attempts=5),
        Stage("preprocess_climate", "Preprocess iklim", [m("02_preprocessing.preprocess_climate")],
              outputs=["data/processed/climate/climate_tier1_mean.csv"]),
        Stage("preprocess_target", "Target r(t,h)", [m("02_preprocessing.build_target")],
              outputs=["data/processed/target/target_dataset.csv"]),
        Stage("preprocess_dataset", "Dataset final & split", [m("02_preprocessing.build_dataset")],
              outputs=[f + n for n in ("dataset_F1_train.csv", "dataset_F1_val.csv", "dataset_F2_train.csv",
                                       "dataset_F2_val.csv", "dataset_final_train.csv", "dataset_test.csv",
                                       "dataset_prospektif_train.csv")]),
    ]
    for mdl in BASELINES:
        st.append(Stage(f"train_search_{mdl}", f"Search {mdl}", [m("03_training.training", "search", "--model", mdl)],
                        outputs=[f"results/frozen/{mdl}.json"]))
    for mdl in BASELINES:
        st.append(Stage(f"train_validate_{mdl}", f"Validasi 5 seed {mdl}",
                        [m("03_training.training", "validate", "--model", mdl)],
                        outputs=[f"results/validation/{mdl}.csv"]))
    st += [
        Stage("train_search_arifnet", "Search ARIF-Net (40 kandidat + cek ulang)",
              [m("03_training.training", "search", "--model", "arifnet")], outputs=["results/frozen/arifnet.json"]),
        Stage("train_validate_arifnet", "Validasi ARIF-Net A0",
              [m("03_training.training", "validate", "--model", "arifnet")], outputs=["results/validation/arifnet.csv"]),
        Stage("train_ablate_arifnet", "Ablation ARIF-Net (12 varian)",
              [m("03_training.training", "ablate", "--model", "arifnet")],
              outputs=["results/validation/arifnet__X-1.csv"]),
        Stage("analyze_validation", "Gap analysis (validasi)", [m("03_training.analyze_gaps", "--source", "validation")],
              outputs=["results/gap_analysis/gap_analysis_report.md"]),
        Stage("train_test_old", "Test lama 2024-07 s.d. 2026-09 (eksploratif, sekali buka)",
              [m("03_training.training", "test", "--model", "all")], outputs=["results/test/OPENED.json"],
              done_if=opened_finished("results/test/OPENED.json")),
        Stage("register_prospective", "Registrasi uji prospektif (sebelum data sesudah 2026-09-30)",
              [m("03_training.training", "register", "--model", "all")],
              outputs=["results/prospektif/REGISTERED.json"], attempts=1,
              done_if=exists("results/prospektif/REGISTERED.json")),
        Stage("fit_final_arifnet", "Retraining final ARIF-Net (data s.d. 2026-09-30)", [m("04_arif_net.fit_final")],
              outputs=["results/models/arifnet/model_card.json"]),
    ]
    return st


def prospective_stages() -> list[Stage]:
    return [
        Stage("p_collect_bbm", "[Prospektif] BBM", [m("01_collection.collect_bbm")]),
        Stage("p_collect_calendar", "[Prospektif] Kalender", [m("01_collection.collect_calendar")]),
        Stage("p_collect_pihps", "[Prospektif] PIHPS", [m("01_collection.collect_pihps", "full")],
              check=m("01_collection.collect_pihps", "verify"), attempts=10, repeat_until_ok=True),
        Stage("p_collect_climate", "[Prospektif] Iklim", [m("01_collection.collect_climate")],
              check=m("01_collection.collect_climate", "--verify"), attempts=10, repeat_until_ok=True),
        Stage("p_collect_news_index", "[Prospektif] Indeks berita", [m("01_collection.collect_news", "index")],
              attempts=20, repeat_until_ok=True),
        Stage("p_collect_news_articles", "[Prospektif] Isi berita", [m("01_collection.collect_news", "articles")],
              attempts=20, repeat_until_ok=True),
        Stage("p_collect_news_normalize", "[Prospektif] Normalisasi berita",
              [m("01_collection.collect_news", "normalize")], check=m("01_collection.collect_news", "verify")),
        Stage("p_preprocess", "[Prospektif] Preprocessing", [
            m("02_preprocessing.preprocess_pihps"), m("02_preprocessing.preprocess_news"),
            m("02_preprocessing.preprocess_climate"), m("02_preprocessing.build_target"),
            m("02_preprocessing.build_dataset")], outputs=["data/final/dataset_prospektif_test.csv"]),
        Stage("p_open", "[Prospektif] Pembukaan uji prospektif (sekali)",
              [m("03_training.training", "prospective", "--model", "all")],
              outputs=["results/prospektif/OPENED.json"], attempts=2,
              done_if=opened_finished("results/prospektif/OPENED.json")),
        Stage("p_analyze", "[Prospektif] Gap analysis hasil prospektif",
              [m("03_training.analyze_gaps", "--source", "prospektif")]),
    ]


# ───────────────────────────────────────────── state
def load_state() -> dict:
    return load_json(STATE_FILE, default={"stages": {}}) or {"stages": {}}


def save_state(state: dict) -> None:
    atomic_write_text(STATE_FILE, json.dumps(state, indent=1, ensure_ascii=False))


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def outputs_ok(stage: Stage) -> bool:
    return all((ROOT / o).exists() for o in stage.outputs)


def run_cmd(cmd: list[str], logf, env: dict) -> int:
    logf.write(f"\n$ {' '.join(cmd[3:])}\n")
    logf.flush()
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        for line in p.stdout:
            sys.stdout.write(line)
            logf.write(line)
        return p.wait()
    except KeyboardInterrupt:
        p.terminate()
        p.wait()
        raise


def execute(stage: Stage, state: dict, env: dict, max_attempts: int | None) -> bool:
    rec = state["stages"].setdefault(stage.name, {"status": "pending", "attempts": 0})
    attempts = max_attempts or stage.attempts
    settings.LOGS.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        rec.update(status="running", attempts=rec.get("attempts", 0) + 1, started=now())
        save_state(state)
        print(f"\n{'=' * 78}\n▶ {stage.name}: {stage.title}  (percobaan {attempt}/{attempts})\n{'=' * 78}", flush=True)
        t0 = time.time()
        with open(settings.LOGS / f"run_all_{stage.name}.log", "a", encoding="utf-8") as logf:
            rc = 0
            for cmd in stage.cmds:
                rc = run_cmd(cmd, logf, env)
                if rc != 0:
                    break
            if rc == 0 and stage.check:
                rc = run_cmd(stage.check, logf, env)
        ok = rc == 0 and outputs_ok(stage)
        rec.update(last_rc=rc, seconds=round(time.time() - t0, 1), finished=now())
        if ok:
            rec["status"] = "done"
            save_state(state)
            print(f"✓ {stage.name} selesai ({rec['seconds']:.0f} s)", flush=True)
            return True
        rec["status"] = "failed"
        save_state(state)
        if attempt < attempts:
            wait = 30 if stage.repeat_until_ok else min(900, 60 * 2 ** (attempt - 1))
            print(f"✗ {stage.name} belum lulus (rc={rc}); diulang dalam {wait} s ...", flush=True)
            time.sleep(wait)
    print(f"\n✗ BERHENTI di {stage.name}. Lihat logs/run_all_{stage.name}.log, perbaiki penyebabnya, lalu jalankan "
          f"ulang `python run_all.py` (tahap yang sudah selesai tidak diulang).", flush=True)
    return False


def show_status(stages: list[Stage], state: dict) -> None:
    print(f"{'Tahap':<30}{'Status':<10}{'Percobaan':>10}  Keterangan")
    print("-" * 90)
    for s in stages:
        r = state["stages"].get(s.name, {})
        status = r.get("status", "pending")
        if status == "done" and not outputs_ok(s):
            status = "stale"
        print(f"{s.name:<30}{status:<10}{r.get('attempts', 0):>10}  {s.title}")


def clean() -> int:
    targets = [settings.DATA_RAW, settings.DATA_PROCESSED, settings.DATA_FINAL, settings.DATA / "models",
               settings.RESULTS, settings.LOGS, settings.STATE]
    print("Akan DIHAPUS permanen dari repo ini:\n  " + "\n  ".join(str(t) for t in targets))
    if input("Ketik HAPUS untuk melanjutkan: ").strip() != "HAPUS":
        print("Dibatalkan.")
        return 1
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
    for d in (settings.DATA_RAW, settings.DATA_PROCESSED, settings.DATA_FINAL, settings.RESULTS, settings.LOGS):
        d.mkdir(parents=True, exist_ok=True)
        (d / ".gitkeep").touch()
    print("Bersih. Jalankan `python run_all.py` untuk memulai dari awal.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ARIF-Net run all (resumable).")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--prospective", action="store_true", help="fase uji prospektif (sesudah cutoff)")
    ap.add_argument("--only", help="jalankan satu tahap saja")
    ap.add_argument("--from", dest="from_stage", help="ulangi mulai tahap ini (status tahap sesudahnya direset)")
    ap.add_argument("--max-attempts", type=int, default=None)
    ap.add_argument("--no-keep-awake", action="store_true")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    if args.clean:
        return clean()
    stages = prospective_stages() if args.prospective else dev_stages()
    names = [s.name for s in stages]
    state = load_state()
    if args.status:
        show_status(dev_stages() + prospective_stages(), state)
        return 0

    env = dict(os.environ, PYTHONUTF8="1", ARIFNET_PHASE="prospective" if args.prospective else "development")
    if args.prospective:
        cutoff = date.fromisoformat(settings.project()["prospective"]["cutoff"])
        ready = cutoff + timedelta(days=PUBLICATION_LAG_DAYS)
        reg = settings.RESULTS / "prospektif" / "REGISTERED.json"
        if not reg.exists():
            print("Uji prospektif belum teregistrasi: selesaikan dulu `python run_all.py` (fase pengembangan).")
            return 2
        if date.today() < ready:
            print(f"Belum waktunya: data sampai cutoff {cutoff} baru lengkap sekitar {ready}. "
                  f"Jalankan `python run_all.py --prospective` pada/atau sesudah {ready}.")
            return 2
    if args.only and args.only not in names:
        print(f"Tahap tidak dikenal: {args.only}. Pilihan: {', '.join(names)}")
        return 2
    if args.from_stage:
        if args.from_stage not in names:
            print(f"Tahap tidak dikenal: {args.from_stage}")
            return 2
        for n in names[names.index(args.from_stage):]:
            state["stages"].pop(n, None)
        save_state(state)

    todo = [s for s in stages if (args.only == s.name) or (not args.only)]
    with ProcessLock(LOCK_FILE), keep_awake(not args.no_keep_awake):
        t0 = time.time()
        for s in todo:
            r = state["stages"].get(s.name, {})
            if not args.only and r.get("status") == "done" and outputs_ok(s):
                print(f"• {s.name}: sudah selesai, dilewati")
                continue
            if s.done_if and s.done_if():
                state["stages"][s.name] = {**r, "status": "done", "finished": r.get("finished", now())}
                save_state(state)
                print(f"• {s.name}: keluaran final sudah ada, dilewati")
                continue
            try:
                if not execute(s, state, env, args.max_attempts):
                    return 1
            except KeyboardInterrupt:
                state["stages"][s.name]["status"] = "interrupted"
                save_state(state)
                print(f"\nDihentikan pengguna di {s.name}. Jalankan ulang perintah yang sama untuk melanjutkan.")
                return 130
        hrs = (time.time() - t0) / 3600
    if args.only:
        return 0
    print(f"\n✓ SEMUA TAHAP {'PROSPEKTIF' if args.prospective else 'PENGEMBANGAN'} SELESAI ({hrs:.1f} jam).")
    if not args.prospective:
        cutoff = settings.project()["prospective"]["cutoff"]
        print(f"Langkah berikutnya: sesudah {cutoff} + {PUBLICATION_LAG_DAYS} hari, jalankan "
              "`python run_all.py --prospective`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
