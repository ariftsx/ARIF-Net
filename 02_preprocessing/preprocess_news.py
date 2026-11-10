"""
ARIF-Net -- Preprocessing berita: sentimen & agregasi fitur news.

Membaca articles_relevant.csv + body text -> menghasilkan fitur news per hari:
  - news_count: jumlah berita relevan per hari per komoditas
  - sentiment_mean/min/max: skor sentimen rata-rata/min/max per hari
  - topic_counts: jumlah berita per topik per hari
  - body_avg_length: panjang rata-rata isi berita

Model sentimen: IndoBERT (configs/sentiment.json, revisi dikunci), lihat 02_preprocessing/sentiment.py.
Tidak ada fallback diam-diam: bila model tidak tersedia, proses berhenti dengan galat.

Output: data/processed/news/news_features.csv

Contoh:
  python -m 02_preprocessing.preprocess_news [--method indobert|keyword]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from arifnet_core import settings
from arifnet_core.logs import setup_logging

from . import sentiment
from .utils import DATA_PROCESSED, load_json, now_utc, save_df, save_json

NEWS_PROCESSED = DATA_PROCESSED / "news"
OUT = DATA_PROCESSED / "news"


def load_articles() -> pd.DataFrame:
    """Baca articles_relevant.csv dari collection/normalize."""
    path = NEWS_PROCESSED / "articles_relevant.csv"
    if not path.exists():
        logging.warning("articles_relevant.csv tidak ditemukan!")
        return pd.DataFrame()
    # published_at_wib dibaca sebagai teks ISO (mis. 2019-01-01T17:55:45+07:00) agar penanda jam ("T") tetap
    # terbaca oleh aturan tanggal tersedia di aggregate_daily.
    return pd.read_csv(path, dtype={"article_id": str, "published_at_wib": str}, keep_default_na=False)


def simple_sentiment(text: str) -> float:
    """Skor kata kunci (hanya untuk perbandingan/uji; BUKAN metode utama). Rentang -1..1."""
    if not text:
        return 0.0
    text = text.lower()
    lex = load_json(settings.CONFIG / "sentiment_keywords.json")
    pos_count = sum(1 for w in lex["positive"] if w in text)
    neg_count = sum(1 for w in lex["negative"] if w in text)
    total = pos_count + neg_count
    return 0.0 if total == 0 else (pos_count - neg_count) / total


def compute_sentiment(articles: pd.DataFrame, method: str = "indobert") -> pd.DataFrame:
    """Skor sentimen per artikel. `indobert` (bawaan) memakai 02_preprocessing.sentiment dengan cache resumable."""
    articles = articles.copy()
    texts = sentiment.load_article_texts(articles)
    if method == "indobert":
        cache = sentiment.score_all(texts, settings.ROOT / sentiment.config()["cache"])
        missing = [t["article_id"] for t in texts if t["article_id"] not in cache]
        if missing:
            raise RuntimeError(f"{len(missing)} artikel belum terskor IndoBERT")
        for col in ("sentiment", "p_positif", "p_netral", "p_negatif", "n_chunks"):
            articles[col] = [cache[t["article_id"]][col] for t in texts]
    elif method == "keyword":
        articles["sentiment"] = [simple_sentiment(t["title"] + " " + t["body"]) for t in texts]
    else:
        raise ValueError(f"metode sentimen tidak dikenal: {method}")
    return articles


def aggregate_daily(articles: pd.DataFrame) -> pd.DataFrame:
    """Agregasi berita per hari -> fitur tabular."""
    if articles.empty:
        return pd.DataFrame()

    # Tanggal tersedia (Data Contract §6, P1-DG-34): ber-jam -> tanggal terbit WIB;
    # tanggal saja (tanpa jam / T00:00:00, mis. detik) -> +1 hari; tanpa waktu terbit -> dikeluarkan.
    # Fitur origin t hanya dari artikel dengan tanggal tersedia <= t.
    raw = articles["published_at_wib"].astype(str)
    date_only = ~raw.str.contains("T") | raw.str.contains("T00:00:00")
    pub = pd.to_datetime(raw.str[:10], errors="coerce")
    articles = articles.assign(pub_date=(pub + pd.to_timedelta(date_only.astype(int), unit="D")).dt.date)
    articles = articles[pub.notna()]

    # Parse topics
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "news_scope.json"
    scope = load_json(cfg_path)
    all_topics = list(scope["topics"].keys())

    daily_records = []
    for pub_date, group in articles.groupby("pub_date"):
        record = {
            "date": str(pub_date),
            "news_count": len(group),
            "news_count_with_body": int((group["body_length"].astype(int) > 0).sum()),
            "sentiment_mean": float(group["sentiment"].mean()),
            "sentiment_min": float(group["sentiment"].min()),
            "sentiment_max": float(group["sentiment"].max()),
            "sentiment_std": float(group["sentiment"].std()) if len(group) > 1 else 0.0,
            "body_avg_length": float(group["body_length"].astype(int).mean()),
        }
        # Count per topic
        for topic in all_topics:
            count = sum(1 for _, r in group.iterrows()
                        if topic in str(r.get("topics_matched", "")))
            record[f"news_topic_{topic}"] = count
        daily_records.append(record)

    return pd.DataFrame(daily_records).sort_values("date").reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Preprocessing news ARIF-Net.")
    ap.add_argument("--method", choices=["indobert", "keyword"], default=sentiment.config()["method"])
    args = ap.parse_args()

    setup_logging("preprocess_news")
    articles = load_articles()
    OUT.mkdir(parents=True, exist_ok=True)
    if articles.empty:
        logging.error("Tidak ada artikel relevan; jalankan collection berita dulu.")
        return 1

    logging.info("Articles loaded: %d baris", len(articles))
    articles = compute_sentiment(articles, method=args.method)
    daily = aggregate_daily(articles)
    save_df(daily, OUT / "news_features.csv")
    logging.info("News features: %d hari -> news_features.csv", len(daily))
    save_df(articles, OUT / "articles_with_sentiment.csv")

    cfg = sentiment.config()
    save_json(OUT / "preprocess_news_report.json", {
        "step": "preprocess_news",
        "n_articles": len(articles),
        "n_days": len(daily),
        "sentiment_method": args.method,
        "sentiment_model": cfg["model"] if args.method == "indobert" else None,
        "finished_at_utc": now_utc(),
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
