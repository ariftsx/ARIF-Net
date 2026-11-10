"""
ARIF-Net -- Sentimen berita dengan IndoBERT (configs/sentiment.json).

Model: crypter70/IndoBERT-Sentiment-Analysis (IndoBERT base, 3 kelas: positif, netral, negatif), revisi dikunci ke
commit hash. Setiap artikel diskor dari judul dan isinya:

  1. Judul menjadi satu potongan; isi dipecah per paragraf lalu digabung berurutan selama jumlah token <= batas
     model (termasuk token khusus). Paragraf yang sendirian melewati batas dipecah di batas kata. Tanpa tumpang
     tindih, sehingga seluruh isi ikut dinilai (tidak dipotong di 512 token pertama).
  2. Probabilitas kelas artikel = rata-rata probabilitas potongan, berbobot jumlah token potongan.
  3. Skor sentimen = P(positif) - P(negatif) dalam rentang [-1, 1].

Hasil per artikel disimpan bertahap di cache JSONL (di-fsync per batch). Bila proses terhenti (listrik, internet,
Ctrl+C), run berikutnya melanjutkan dari artikel yang belum diskor. Entri cache diikat ke revisi model dan sha256
teks, sehingga teks atau model yang berubah otomatis diskor ulang.

Contoh:
  python -m 02_preprocessing.sentiment download      # unduh model (sekali, resumable)
  python -m 02_preprocessing.sentiment score         # skor semua artikel relevan
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from arifnet_core import settings
from arifnet_core.io import load_json, now_utc
from arifnet_core.logs import setup_logging

CFG_PATH = settings.CONFIG / "sentiment.json"
MODELS_DIR = settings.DATA / "models" / "hf"
NEWS = settings.DATA_PROCESSED / "news"
CLASSES = ("positif", "netral", "negatif")
LABEL_ALIASES = {"positive": "positif", "positif": "positif", "pos": "positif",
                 "neutral": "netral", "netral": "netral", "neu": "netral",
                 "negative": "negatif", "negatif": "negatif", "neg": "negatif"}

log = logging.getLogger("sentiment")


def config() -> dict:
    return load_json(CFG_PATH)


# ───────────────────────────────────────────── logika teks (dapat diuji tanpa model)
def split_long(paragraph: str, count: Callable[[str], int], budget: int) -> list[str]:
    """Paragraf > budget token dipecah di batas kata menjadi potongan <= budget (kata tunggal > budget tetap utuh)."""
    pieces, cur = [], []
    for word in paragraph.split():
        if cur and count(" ".join(cur + [word])) > budget:
            pieces.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def body_chunks(text: str, count: Callable[[str], int], budget: int) -> list[str]:
    """Paragraf digabung berurutan selama <= budget token; paragraf > budget dipecah; tanpa tumpang tindih."""
    if budget <= 0:
        raise ValueError("budget token <= 0")
    chunks, cur, cur_n = [], [], 0
    for p in (x.strip() for x in (text or "").split("\n")):
        if not p:
            continue
        n = count(p)
        if n > budget:
            if cur:
                chunks.append("\n".join(cur))
                cur, cur_n = [], 0
            chunks += split_long(p, count, budget)
        elif cur and cur_n + n > budget:
            chunks.append("\n".join(cur))
            cur, cur_n = [p], n
        else:
            cur.append(p)
            cur_n += n
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def label_order(id2label: dict) -> list[str]:
    """Urutan kelas model → nama kelas ARIF-Net; label yang tidak dikenal menghentikan proses."""
    out = []
    for i in sorted(int(k) for k in id2label):
        raw = id2label[i] if i in id2label else id2label[str(i)]
        name = str(raw).strip().lower()
        if name not in LABEL_ALIASES:
            raise ValueError(f"label model tidak dikenal: {raw!r}")
        out.append(LABEL_ALIASES[name])
    if sorted(out) != sorted(CLASSES):
        raise ValueError(f"kelas model {out} != {CLASSES}")
    return out


def aggregate(probs: np.ndarray, weights: Iterable[int]) -> np.ndarray:
    w = np.asarray(list(weights), float)
    return (np.asarray(probs, float) * w[:, None]).sum(axis=0) / w.sum()


def text_sha(title: str, body: str) -> str:
    return hashlib.sha256(f"{title}\n\n{body}".encode()).hexdigest()


# ───────────────────────────────────────────── model
def resolve_device(pref: str) -> str:
    import torch
    pref = (settings.env("ARIFNET_SENTIMENT_DEVICE", pref) or "auto").lower()
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def download(cfg: dict | None = None) -> Path:
    """Unduh snapshot model (resumable; tidak mengunduh ulang bila sudah lengkap)."""
    from huggingface_hub import snapshot_download
    m = (cfg or config())["model"]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 6):
        try:
            path = snapshot_download(repo_id=m["repo"], revision=m["revision"], cache_dir=str(MODELS_DIR),
                                     allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"])
            log.info("Model sentimen siap: %s@%s", m["repo"], m["revision"][:10])
            return Path(path)
        except Exception as exc:                                      # noqa: BLE001 — jaringan; diulang
            wait = min(600, 30 * 2 ** (attempt - 1))
            log.warning("Unduh model gagal (%s/5): %s -> ulang dalam %ss", attempt, exc, wait)
            time.sleep(wait)
    raise ConnectionError("Model sentimen tidak dapat diunduh; periksa koneksi lalu jalankan ulang.")


class Scorer:
    def __init__(self, cfg: dict | None = None, model_path: str | Path | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.cfg = cfg or config()
        m = self.cfg["model"]
        src = {"pretrained_model_name_or_path": str(model_path)} if model_path else \
            {"pretrained_model_name_or_path": m["repo"], "revision": m["revision"], "cache_dir": str(MODELS_DIR)}
        local = model_path is not None or os.environ.get("HF_HUB_OFFLINE") == "1"
        try:
            self.tok = AutoTokenizer.from_pretrained(**src, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(**src, local_files_only=True)
        except OSError:
            if local:
                raise
            download(self.cfg)
            self.tok = AutoTokenizer.from_pretrained(**src, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(**src, local_files_only=True)
        self.device = resolve_device(self.cfg.get("device", "auto"))
        self.model.to(self.device).eval()
        self.order = label_order(self.model.config.id2label)
        limit = int(m.get("max_tokens", 512))
        mpe = getattr(self.model.config, "max_position_embeddings", limit)
        if getattr(self.model.config, "model_type", "") in ("roberta", "xlm-roberta"):
            mpe -= 2
        self.max_len = min(limit, mpe)
        self.budget = self.max_len - self.tok.num_special_tokens_to_add(pair=False)
        self.batch = int(settings.env_int("ARIFNET_SENTIMENT_BATCH", self.cfg.get("batch_size", 16)))

    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def segments(self, title: str, body: str) -> list[str]:
        segs = [title.strip()] if title and title.strip() else []
        segs += body_chunks(body, self.count, self.budget)
        return segs or [""]

    def probs(self, texts: list[str]) -> tuple[np.ndarray, list[int]]:
        import torch
        out, lens = [], []
        for i in range(0, len(texts), self.batch):
            enc = self.tok(texts[i:i + self.batch], truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt")
            lens += enc["attention_mask"].sum(1).tolist()
            with torch.inference_mode():
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        p = np.concatenate(out) if out else np.zeros((0, 3))
        return p[:, [self.order.index(c) for c in CLASSES]], [int(n) for n in lens]

    def score_articles(self, articles: list[dict]) -> list[dict]:
        """articles: [{article_id, title, body}] → hasil per artikel (urutan sama)."""
        segs, owner = [], []
        for k, a in enumerate(articles):
            s = self.segments(a["title"], a["body"])
            segs += s
            owner += [k] * len(s)
        P, lens = self.probs(segs)
        owner = np.asarray(owner)
        res = []
        for k, a in enumerate(articles):
            m = owner == k
            agg = aggregate(P[m], np.asarray(lens)[m])
            res.append({"article_id": a["article_id"], "text_sha256": text_sha(a["title"], a["body"]),
                        "model": self.cfg["model"]["repo"], "revision": self.cfg["model"]["revision"],
                        "p_positif": round(float(agg[0]), 6), "p_netral": round(float(agg[1]), 6),
                        "p_negatif": round(float(agg[2]), 6), "sentiment": round(float(agg[0] - agg[2]), 6),
                        "n_chunks": int(m.sum()), "n_tokens": int(np.asarray(lens)[m].sum())})
        return res


# ───────────────────────────────────────────── cache tahan putus
def read_cache(path: Path) -> dict[str, dict]:
    out = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:                                        # baris terakhir terpotong saat mati listrik
                continue
            out[rec["article_id"]] = rec
    return out


def append_cache(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        if fh.tell() > 0:
            fh.write("\n")
        fh.write("\n".join(json.dumps(r, ensure_ascii=False) for r in records))
        fh.flush()
        os.fsync(fh.fileno())


def score_all(articles: list[dict], cache_path: Path, scorer_factory=Scorer, per_flush: int = 32) -> dict[str, dict]:
    """Skor semua artikel; yang sudah ada di cache (revisi & teks sama) dilewati."""
    cfg = config()
    rev = cfg["model"]["revision"]
    cache = read_cache(cache_path)
    todo = [a for a in articles
            if not ((c := cache.get(a["article_id"])) and c.get("revision") == rev
                    and c.get("text_sha256") == text_sha(a["title"], a["body"]))]
    log.info("Sentimen: %d artikel, %d dari cache, %d perlu diskor", len(articles), len(articles) - len(todo), len(todo))
    if todo:
        scorer = scorer_factory(cfg)
        log.info("Model %s@%s di %s, batas %d token", cfg["model"]["repo"], rev[:10], scorer.device, scorer.max_len)
        t0, done = time.time(), 0
        for i in range(0, len(todo), per_flush):
            recs = scorer.score_articles(todo[i:i + per_flush])
            append_cache(cache_path, recs)
            for r in recs:
                cache[r["article_id"]] = r
            done += len(recs)
            if done % (per_flush * 20) == 0 or done == len(todo):
                rate = done / max(1e-9, time.time() - t0)
                log.info("  %d/%d artikel (%.1f/detik, sisa ±%.0f menit)", done, len(todo), rate,
                         (len(todo) - done) / max(rate, 1e-9) / 60)
    return cache


def load_article_texts(articles) -> list[dict]:
    text_dir = NEWS / "article_texts"
    out = []
    for _, row in articles.iterrows():
        f = text_dir / f"{row['article_id']}.txt"
        body = f.read_text(encoding="utf-8") if f.exists() else ""
        out.append({"article_id": row["article_id"], "title": str(row.get("title", "") or ""), "body": body})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Sentimen berita IndoBERT ARIF-Net.")
    ap.add_argument("cmd", choices=["download", "score"])
    args = ap.parse_args()
    setup_logging(f"sentiment_{args.cmd}")
    if args.cmd == "download":
        download()
        return 0
    import pandas as pd
    path = NEWS / "articles_relevant.csv"
    if not path.exists():
        log.error("%s tidak ada -- jalankan collection berita (normalize) dulu.", path)
        return 1
    arts = load_article_texts(pd.read_csv(path, dtype={"article_id": str}))
    cache = score_all(arts, settings.ROOT / config()["cache"])
    missing = [a["article_id"] for a in arts if a["article_id"] not in cache]
    log.info("SELESAI %s: %d artikel terskor", now_utc(), len(arts) - len(missing))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
