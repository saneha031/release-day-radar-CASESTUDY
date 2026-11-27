#!/usr/bin/env python3
"""
Step 4: PySpark Big-Data Text Pipeline (>50,000 Rows), Sentiment Calibration (IMDb 50K),
Aspect Mining, and Paid-Buzz / Near-Duplicate Burst Detection.

Processes:
- 50,000 IMDb Movie Reviews (25K train + 25K test practice/benchmark corpus)
- All cleaned 2025-26 Indian film Reddit posts & comments
- All 14 Wikipedia Critical Reception texts

Outputs:
- data/cleaned/audience_reviews_scored.csv
- data/cleaned/pyspark_film_aggregates.csv
- data/cleaned/pyspark_top_terms.csv
- data/cleaned/films.csv (updated with critic_vader_compound, critic_ml_pos_prob, critic_sentiment_index)
- data/cleaned/daily_buzz.csv (updated with reddit_post_count, reddit_comment_count, reddit_mean_sentiment)
- outputs/pyspark_summary.json
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import HashingTF, IDF, RegexTokenizer, StopWordsRemover
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "cleaned"
OUT_DIR = ROOT / "outputs"

CUSTOM_STOPWORDS = [
    "movie", "film", "movies", "films", "watch", "watching", "watched", "one",
    "like", "just", "really", "also", "even", "much", "get", "got", "see", "seen",
    "good", "bad", "great", "would", "could", "make", "made", "still", "well",
    "br", "amp", "https", "http", "www", "com", "reddit", "user", "hai", "nahi",
    "bhi", "kya", "mein", "aur", "tha", "the", "this", "that", "they", "what",
]

ASPECT_PATTERNS = {
    "aspect_story": r"\b(story|script|screenplay|plot|writing|written|twist|climax|second half|first half|narrative|dialogues?)\b",
    "aspect_acting": r"\b(acting|actor|actress|performance|performances|cast|hero|villain|role|chemistry|ranveer|vicky|salman|hrithik|ntr|rajini|rajinikanth|mohanlal|ram charan|pawan|kalyani|ahaan|aneet|sunny)\b",
    "aspect_music": r"\b(music|bgm|song|songs|soundtrack|score|album|lyrics|singer|arijit|anirudh|thaman|rahman)\b",
    "aspect_vfx_action": r"\b(vfx|cgi|action|stunt|stunts|fight|fights|cinematography|visuals|frames|elevation|mass|interval|set)\b",
    "aspect_pacing": r"\b(pacing|pace|length|long|runtime|slow|drag|dragged|boring|lag|edit|editing|tight|rushed|hours)\b",
}


def vader_batch(texts: list[str]) -> list[float]:
    analyzer = SentimentIntensityAnalyzer()
    return [round(float(analyzer.polarity_scores(t or "")["compound"]), 4) for t in texts]


def vader_long_doc_batch(texts: list[str]) -> list[float]:
    """Sentence-level mean VADER compound to prevent saturation on multi-paragraph critic sections."""
    analyzer = SentimentIntensityAnalyzer()
    out: list[float] = []
    for doc in texts:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc or "") if len(s.strip()) >= 15]
        if not sents:
            out.append(0.0)
            continue
        scores = [analyzer.polarity_scores(s)["compound"] for s in sents]
        out.append(round(float(np.mean(scores)), 4))
    return out


def detect_near_duplicates_and_bursts(df_rev: pd.DataFrame) -> pd.DataFrame:
    """
    Spot paid/astroturfed buzz signals per film:
    1. Exact normalized duplicate or TF-IDF cosine similarity >= 0.85 within the same film.
    2. Hourly burst anomalies (hourly comment count z > 3.0) or ultra-short extreme-polarity hype spam.
    """
    df = df_rev.copy()
    df["is_near_duplicate"] = 0
    df["is_burst_anomaly"] = 0

    for fid, grp in df.groupby("film_id"):
        idxs = grp.index.tolist()
        texts = grp["spark_clean_text"].fillna("").tolist()

        # Exact normalized duplicate (for texts with >= 4 words)
        norm_seen: dict[str, int] = {}
        for idx_i, txt in zip(idxs, texts):
            w_cnt = len(txt.split())
            if w_cnt >= 4:
                if txt in norm_seen:
                    df.loc[idx_i, "is_near_duplicate"] = 1
                else:
                    norm_seen[txt] = idx_i

        # TF-IDF cosine similarity >= 0.85 within same film (cap batch safely)
        valid_pairs = [(idx_i, txt) for idx_i, txt in zip(idxs, texts) if len(txt.split()) >= 5]
        if len(valid_pairs) >= 5:
            v_idxs = [p[0] for p in valid_pairs]
            v_texts = [p[1] for p in valid_pairs]
            vec = TfidfVectorizer(min_df=1, max_features=3000, ngram_range=(1, 2))
            mat = vec.fit_transform(v_texts)
            sim = cosine_similarity(mat)
            np.fill_diagonal(sim, 0.0)
            max_sims = sim.max(axis=1)
            for idx_i, ms in zip(v_idxs, max_sims):
                if ms >= 0.85:
                    df.loc[idx_i, "is_near_duplicate"] = 1

        # Hourly posting burst anomaly + ultra-short extreme-polarity spam
        dt_hr = pd.to_datetime(grp["created_utc"]).dt.floor("h")
        hr_counts = dt_hr.value_counts()
        if len(hr_counts) >= 4 and hr_counts.std(ddof=0) > 0:
            z_hr = (hr_counts - hr_counts.mean()) / hr_counts.std(ddof=0)
            burst_hours = set(z_hr[z_hr > 3.0].index)
            burst_mask = dt_hr.isin(burst_hours)
            df.loc[grp.index[burst_mask], "is_burst_anomaly"] = 1

        short_spam = (grp["word_count"] <= 7) & (grp["vader_compound"].abs() >= 0.70)
        df.loc[grp.index[short_spam], "is_burst_anomaly"] = 1

    return df


def main() -> None:
    t_start = time.time()
    spark = (
        SparkSession.builder.master("local[*]")
        .appName("ReleaseDayRadar_PySpark_Pipeline")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # 1. Load 50K IMDb corpus + cleaned 2025-26 Reddit reviews into Spark
    df_imdb_tr_pd = pd.read_parquet(RAW_DIR / "imdb_50k_train.parquet")[["text", "label"]]
    df_imdb_te_pd = pd.read_parquet(RAW_DIR / "imdb_50k_test.parquet")[["text", "label"]]
    df_rev_pd = pd.read_csv(CLEAN_DIR / "reddit_reviews_clean.csv")
    df_films_pd = pd.read_csv(CLEAN_DIR / "films.csv")
    df_critics_pd = pd.read_csv(CLEAN_DIR / "critic_reception_clean.csv")

    sdf_train = spark.createDataFrame(df_imdb_tr_pd).withColumn("split", F.lit("train"))
    sdf_test = spark.createDataFrame(df_imdb_te_pd).withColumn("split", F.lit("test"))
    sdf_imdb = sdf_train.unionByName(sdf_test).withColumn("corpus", F.lit("imdb_50k"))

    sdf_reddit = spark.createDataFrame(
        df_rev_pd[["review_id", "film_id", "source_type", "subreddit", "created_utc", "obs_date", "days_from_release", "score", "clean_text"]]
    )

    imdb_n = sdf_imdb.count()
    reddit_n = sdf_reddit.count()
    total_rows_processed = imdb_n + reddit_n
    print(f"[PySpark] Loaded {imdb_n:,} IMDb reviews + {reddit_n:,} 2025-26 Reddit reviews = {total_rows_processed:,} total text rows!", flush=True)
    assert total_rows_processed >= 50_000, "PySpark requirement requires >= 50,000 text rows!"

    # 2. Spark SQL Distributed Cleaning, Length Stats & Aspect Tagging
    def clean_spark_col(sdf, col_name: str):
        c = F.lower(F.col(col_name))
        c = F.regexp_replace(c, r"<br\s*/?>", " ")
        c = F.regexp_replace(c, r"https?://\S+", " ")
        c = F.regexp_replace(c, r"[^a-z0-9\s]", " ")
        c = F.regexp_replace(c, r"\s+", " ")
        return F.trim(c)

    sdf_imdb_clean = (
        sdf_imdb.withColumn("spark_clean_text", clean_spark_col(sdf_imdb, "text"))
        .withColumn("char_len", F.length("spark_clean_text"))
        .withColumn("word_count", F.size(F.split(F.col("spark_clean_text"), r"\s+")))
    )

    sdf_red_clean = (
        sdf_reddit.withColumn("spark_clean_text", clean_spark_col(sdf_reddit, "clean_text"))
        .withColumn("char_len", F.length("spark_clean_text"))
        .withColumn(
            "word_count",
            F.when(F.col("spark_clean_text") == "", F.lit(0)).otherwise(F.size(F.split(F.col("spark_clean_text"), r"\s+"))),
        )
    )
    for asp_col, pat in ASPECT_PATTERNS.items():
        sdf_red_clean = sdf_red_clean.withColumn(
            asp_col, F.when(F.col("spark_clean_text").rlike(pat), F.lit(1)).otherwise(F.lit(0))
        )

    # 3. Term-Frequency Counting via Tokenizer + StopWordsRemover + explode()
    tok = RegexTokenizer(inputCol="spark_clean_text", outputCol="raw_tokens", pattern=r"\s+", minTokenLength=3)
    sw_default = StopWordsRemover.loadDefaultStopWords("english")
    remover = StopWordsRemover(
        inputCol="raw_tokens",
        outputCol="filtered_tokens",
        stopWords=sw_default + CUSTOM_STOPWORDS,
    )

    sdf_imdb_tok = remover.transform(tok.transform(sdf_imdb_clean))
    top_imdb_terms = (
        sdf_imdb_tok.select(F.explode("filtered_tokens").alias("term"))
        .filter(~F.col("term").rlike(r"^\d+$"))
        .groupBy("term")
        .count()
        .orderBy(F.desc("count"))
        .limit(25)
        .toPandas()
    )
    top_imdb_terms["scope"] = "imdb_50k_global"
    top_imdb_terms["film_id"] = "ALL"

    sdf_red_tok = remover.transform(tok.transform(sdf_red_clean))
    top_film_terms = (
        sdf_red_tok.select("film_id", F.explode("filtered_tokens").alias("term"))
        .filter(~F.col("term").rlike(r"^\d+$"))
        .groupBy("film_id", "term")
        .count()
        .orderBy("film_id", F.desc("count"))
        .toPandas()
    )
    top_film_terms = top_film_terms.groupby("film_id").head(12).reset_index(drop=True)
    top_film_terms["scope"] = "reddit_per_film"
    pd.concat([top_imdb_terms, top_film_terms], ignore_index=True).to_csv(
        CLEAN_DIR / "pyspark_top_terms.csv", index=False
    )

    # 4. Train PySpark MLlib Sentiment Classifier on 25K IMDb Train -> Benchmark vs VADER on 25K IMDb Test
    print("[PySpark] Training MLlib TF-IDF + LogisticRegression on 25K IMDb train split...", flush=True)
    ml_tok = RegexTokenizer(inputCol="spark_clean_text", outputCol="tokens", pattern=r"\s+", minTokenLength=2)
    ml_sw = StopWordsRemover(inputCol="tokens", outputCol="clean_tokens", stopWords=sw_default)
    ml_tf = HashingTF(inputCol="clean_tokens", outputCol="tf", numFeatures=16384)
    ml_idf = IDF(inputCol="tf", outputCol="features", minDocFreq=3)
    ml_lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=25, regParam=0.05)
    pipeline = Pipeline(stages=[ml_tok, ml_sw, ml_tf, ml_idf, ml_lr])

    train_df = sdf_imdb_clean.filter(F.col("split") == "train").cache()
    test_df = sdf_imdb_clean.filter(F.col("split") == "test").cache()
    model = pipeline.fit(train_df)

    test_preds = model.transform(test_df)
    auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    prec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
    rec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

    mllib_metrics = {
        "accuracy": round(float(acc_eval.evaluate(test_preds)), 4),
        "precision": round(float(prec_eval.evaluate(test_preds)), 4),
        "recall": round(float(rec_eval.evaluate(test_preds)), 4),
        "f1": round(float(f1_eval.evaluate(test_preds)), 4),
        "roc_auc": round(float(auc_eval.evaluate(test_preds)), 4),
    }
    print(f"   -> MLlib on 25K IMDb Test: {mllib_metrics}", flush=True)

    # Benchmark VADER on exact same 25K IMDb test split
    print("[Benchmark] Scoring 25K IMDb test split with VADER for direct head-to-head comparison...", flush=True)
    vader_test_scores = vader_batch(df_imdb_te_pd["text"].tolist())
    vader_test_preds = [1 if s >= 0.05 else 0 for s in vader_test_scores]
    y_true = df_imdb_te_pd["label"].astype(int).tolist()
    vader_metrics = {
        "accuracy": round(float(accuracy_score(y_true, vader_test_preds)), 4),
        "precision": round(float(precision_score(y_true, vader_test_preds)), 4),
        "recall": round(float(recall_score(y_true, vader_test_preds)), 4),
        "f1": round(float(f1_score(y_true, vader_test_preds)), 4),
    }
    print(f"   -> VADER on 25K IMDb Test: {vader_metrics}", flush=True)

    # 5. Score 2025-26 Reddit Reviews & Wikipedia Critical Reception with BOTH MLlib & VADER
    red_scored_sdf = model.transform(sdf_red_clean)
    # Extract probability[1] cleanly via UDF-free vector slice or spark.ml.functions.vector_to_array
    from pyspark.ml.functions import vector_to_array
    red_scored_sdf = red_scored_sdf.withColumn("ml_pos_prob", F.round(vector_to_array("probability")[1], 4))

    df_red_scored = red_scored_sdf.select(
        "review_id", "film_id", "source_type", "subreddit", "created_utc", "obs_date",
        "days_from_release", "score", "char_len", "word_count", "clean_text",
        "spark_clean_text", "ml_pos_prob",
        "aspect_story", "aspect_acting", "aspect_music", "aspect_vfx_action", "aspect_pacing",
    ).toPandas()

    df_red_scored["vader_compound"] = vader_batch(df_red_scored["clean_text"].tolist())
    df_red_scored["hybrid_sentiment"] = (
        0.5 * df_red_scored["vader_compound"] + 0.5 * (2.0 * df_red_scored["ml_pos_prob"] - 1.0)
    ).round(4)

    # Detect near-duplicates & hourly bursts
    df_red_scored = detect_near_duplicates_and_bursts(df_red_scored)
    df_red_scored["clean_text_excerpt"] = df_red_scored["clean_text"].str.slice(0, 390)

    # Score Wikipedia Critical Reception
    sdf_crit = spark.createDataFrame(df_critics_pd[["film_id", "canonical_title", "reception_text"]])
    sdf_crit_clean = sdf_crit.withColumn("spark_clean_text", clean_spark_col(sdf_crit, "reception_text"))
    sdf_crit_scored = model.transform(sdf_crit_clean).withColumn(
        "critic_ml_pos_prob", F.round(vector_to_array("probability")[1], 4)
    )
    df_crit_scored = sdf_crit_scored.select("film_id", "canonical_title", "reception_text", "critic_ml_pos_prob").toPandas()
    df_crit_scored["critic_vader_compound"] = vader_long_doc_batch(df_crit_scored["reception_text"].tolist())
    df_crit_scored["critic_sentiment_index"] = (
        0.5 * df_crit_scored["critic_vader_compound"] + 0.5 * (2.0 * df_crit_scored["critic_ml_pos_prob"] - 1.0)
    ).round(4)

    # 6. Spark Film-Level Aggregations + Update films.csv & daily_buzz.csv
    sdf_final_red = spark.createDataFrame(
        df_red_scored[
            [
                "review_id", "film_id", "days_from_release", "word_count", "char_len",
                "vader_compound", "ml_pos_prob", "hybrid_sentiment",
                "aspect_story", "aspect_acting", "aspect_music", "aspect_vfx_action", "aspect_pacing",
                "is_near_duplicate", "is_burst_anomaly",
            ]
        ]
    )
    agg_pdf = (
        sdf_final_red.groupBy("film_id")
        .agg(
            F.count("*").alias("total_reviews"),
            F.round(F.avg("word_count"), 2).alias("avg_word_count"),
            F.expr("percentile_approx(word_count, 0.5)").alias("median_word_count"),
            F.expr("percentile_approx(word_count, 0.9)").alias("p90_word_count"),
            F.round(F.avg("hybrid_sentiment"), 4).alias("mean_hybrid_sentiment"),
            F.sum(F.when(F.col("days_from_release").between(0, 2), 1).otherwise(0)).alias("reviews_72h"),
            F.round(F.avg(F.when(F.col("days_from_release").between(0, 2), F.col("hybrid_sentiment"))), 4).alias("sentiment_72h"),
            F.round(100.0 * F.avg("aspect_story"), 2).alias("pct_aspect_story"),
            F.round(100.0 * F.avg("aspect_acting"), 2).alias("pct_aspect_acting"),
            F.round(100.0 * F.avg("aspect_music"), 2).alias("pct_aspect_music"),
            F.round(100.0 * F.avg("aspect_vfx_action"), 2).alias("pct_aspect_vfx_action"),
            F.round(100.0 * F.avg("aspect_pacing"), 2).alias("pct_aspect_pacing"),
            F.round(100.0 * F.avg(F.when((F.col("is_near_duplicate") == 1) | (F.col("is_burst_anomaly") == 1), 1.0).otherwise(0.0)), 2).alias("suspicious_buzz_pct"),
        )
        .orderBy("film_id")
        .toPandas()
    )
    agg_pdf.to_csv(CLEAN_DIR / "pyspark_film_aggregates.csv", index=False)

    # Update films.csv with critic sentiment scores
    df_films_pd = df_films_pd.drop(
        columns=[c for c in ("critic_vader_compound", "critic_ml_pos_prob", "critic_sentiment_index") if c in df_films_pd.columns]
    ).merge(
        df_crit_scored[["film_id", "critic_vader_compound", "critic_ml_pos_prob", "critic_sentiment_index"]],
        on="film_id",
        how="left",
    )
    df_films_pd.to_csv(CLEAN_DIR / "films.csv", index=False)
    df_crit_scored.to_csv(CLEAN_DIR / "critic_reception_clean.csv", index=False)

    # Update daily_buzz.csv with daily Reddit counts & sentiment
    df_buzz_pd = pd.read_csv(CLEAN_DIR / "daily_buzz.csv")
    daily_red = (
        df_red_scored.groupby(["film_id", "obs_date"], as_index=False)
        .agg(
            reddit_post_count=("source_type", lambda x: int((x == "reddit_post").sum())),
            reddit_comment_count=("source_type", lambda x: int((x == "reddit_comment").sum())),
            reddit_mean_sentiment=("hybrid_sentiment", lambda x: round(float(x.mean()), 4)),
        )
    )
    df_buzz_pd = df_buzz_pd.drop(
        columns=[c for c in ("reddit_post_count", "reddit_comment_count", "reddit_mean_sentiment") if c in df_buzz_pd.columns]
    ).merge(daily_red, on=["film_id", "obs_date"], how="left")
    df_buzz_pd["reddit_post_count"] = df_buzz_pd["reddit_post_count"].fillna(0).astype(int)
    df_buzz_pd["reddit_comment_count"] = df_buzz_pd["reddit_comment_count"].fillna(0).astype(int)
    df_buzz_pd.to_csv(CLEAN_DIR / "daily_buzz.csv", index=False)

    # Save audience_reviews_scored.csv
    out_rev_cols = [
        "review_id", "film_id", "source_type", "subreddit", "created_utc", "obs_date",
        "days_from_release", "score", "char_len", "word_count",
        "vader_compound", "ml_pos_prob", "hybrid_sentiment",
        "aspect_story", "aspect_acting", "aspect_music", "aspect_vfx_action", "aspect_pacing",
        "is_near_duplicate", "is_burst_anomaly", "clean_text_excerpt",
    ]
    df_red_scored[out_rev_cols].to_csv(CLEAN_DIR / "audience_reviews_scored.csv", index=False)

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "spark_version": spark.version,
        "elapsed_seconds": elapsed,
        "imdb_rows_processed": int(imdb_n),
        "reddit_rows_processed": int(reddit_n),
        "critic_rows_processed": int(len(df_crit_scored)),
        "total_text_rows_processed": int(total_rows_processed + len(df_crit_scored)),
        "imdb_25k_test_mllib": mllib_metrics,
        "imdb_25k_test_vader": vader_metrics,
        "mllib_vs_vader_acc_lift_pct_pts": round((mllib_metrics["accuracy"] - vader_metrics["accuracy"]) * 100, 2),
        "total_near_duplicates": int(df_red_scored["is_near_duplicate"].sum()),
        "total_burst_anomalies": int(df_red_scored["is_burst_anomaly"].sum()),
    }
    with open(OUT_DIR / "pyspark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    spark.stop()
    print("\n=== PYSPARK PIPELINE COMPLETE ===")
    print(json.dumps(summary, indent=2))
    print("\n=== FILM-LEVEL PYSPARK AGGREGATES ===")
    print(agg_pdf.to_string(index=False))


if __name__ == "__main__":
    main()
