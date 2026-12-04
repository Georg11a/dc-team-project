# %% [markdown]
# # 00 — Full-corpus ingestion, cleaning, relevance filter check, and Spark benchmarks (PySpark)
#
# **Task:** process the *whole* raw Reddit corpus (all posts from the 10 occupational subreddits,
# Jan 2020 – Sep 2026, downloaded from Arctic Shift in Notebook 01) with Spark, and measure what Spark buys us.
#
# What this notebook does
# 1. **Ingest** every raw JSONL file with an explicit schema; keep only the needed fields.
# 2. **Clean**: drop deleted/removed/empty posts, de-duplicate by post id, build the title+body text, flag AI keywords.
# 3. **Store** as Parquet partitioned by subreddit and year.
# 4. **Relevance filter check**: join the RoBERTa scores (Script 2 output) and apply threshold 0.70;
#    reconcile with the 26,343 final relevant posts (25,219 from RoBERTa ≥ 0.70 + 1,124 from reviewed samples).
# 5. **Full-corpus aggregates**: posts per subreddit-month and the share that is AI-relevant (the RQ3 denominator).
# 6. **Benchmarks** (median of 3 runs each):
#    * JSONL vs Parquet: size on disk and query time; partition pruning
#    * caching: model fit time with and without `.cache()`
#    * partition count: model fit time for 1 … 256 partitions
#    * cores: end-to-end clean + aggregate time for local[1] … local[N]
#
# **Inputs** (edit the CONFIG cell): raw JSONL folder, the final relevant file, optional full RoBERTa score file.
# **Outputs:** `spark_out/posts.parquet`, `spark_out/monthly_counts.csv`, `spark_out/benchmarks/*.csv`, `spark_out/fig/*.png`.
# Runs on one Rivanna node in Spark local mode (see `run_spark_bench.slurm`).

# %% [markdown]
# ## 0. Configuration

# %%
import os, glob, json, time, statistics, shutil
from pathlib import Path

PROJECT = Path(os.environ.get("PROJECT_DIR", "/scratch/wsn4bd/distributed_computing_labs/scripts_v1"))
RAW_GLOB = os.environ.get("RAW_GLOB", str(PROJECT / "data/raw/*.jsonl"))          # Arctic Shift monthly files
FINAL_RELEVANT = os.environ.get("FINAL_RELEVANT", str(PROJECT / "data/relevant_posts_final_10communities.jsonl"))
SCORES_FILE = os.environ.get("SCORES_FILE", "")      # optional: Script-2 output with a RoBERTa score for EVERY post
OUT = Path(os.environ.get("OUT_DIR", str(PROJECT / "spark_out")))
N_CORES = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
DRIVER_MEM = os.environ.get("DRIVER_MEM", "48g")
BENCH_FRAC = float(os.environ.get("BENCH_FRAC", "1.0"))  # lower (e.g. 0.3) if the model benchmarks are too slow
REPEATS = int(os.environ.get("REPEATS", "3"))
THRESHOLD = 0.70
SUBREDDITS = ["cscareerquestions", "ExperiencedDevs", "Accounting", "graphic_design", "UXDesign",
              "Lawyertalk", "LawFirm", "Teachers", "nursing", "medicine"]
(OUT / "benchmarks").mkdir(parents=True, exist_ok=True); (OUT / "fig").mkdir(parents=True, exist_ok=True)
print("raw files:", len(glob.glob(RAW_GLOB)), "| cores:", N_CORES, "| out:", OUT)

# %%
from pyspark.sql import SparkSession, functions as F, types as T

def start_spark(cores=N_CORES, name="ds7200-full-corpus"):
    return (SparkSession.builder.appName(name).master(f"local[{cores}]")
            .config("spark.driver.memory", DRIVER_MEM)
            .config("spark.sql.shuffle.partitions", str(max(cores * 2, 8)))
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())
spark = start_spark()
spark.sparkContext.setLogLevel("ERROR")

def timed(fn, repeats=REPEATS):
    """Run fn() `repeats` times, return the median wall time in seconds and the last result."""
    ts, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts), out

def du(path):
    p = Path(path)
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size

# %% [markdown]
# ## 1. Ingest raw JSONL with an explicit schema
# Arctic Shift records have many fields; reading with a schema keeps only what we need and avoids the
# cost of schema inference over the whole corpus (we time inference once to show that cost too).

# %%
RAW_SCHEMA = T.StructType([
    T.StructField("id", T.StringType()), T.StructField("subreddit", T.StringType()),
    T.StructField("title", T.StringType()), T.StructField("selftext", T.StringType()),
    T.StructField("created_utc", T.DoubleType()), T.StructField("author", T.StringType()),
    T.StructField("num_comments", T.LongType()), T.StructField("score", T.LongType()),
    T.StructField("removed_by_category", T.StringType()),
])
raw_files = sorted(glob.glob(RAW_GLOB))
raw_bytes = sum(os.path.getsize(f) for f in raw_files)

t0 = time.perf_counter(); _ = spark.read.json(raw_files).schema; t_infer = time.perf_counter() - t0
raw = spark.read.schema(RAW_SCHEMA).json(raw_files)
n_raw = raw.count()
print(f"raw rows: {n_raw:,} | raw size: {raw_bytes/1e9:.2f} GB | schema inference alone: {t_infer:.1f}s")

# %% [markdown]
# ## 2. Clean, de-duplicate, feature-engineer
# * normalise subreddit names; keep the 10 study communities
# * drop posts whose title and body are both empty, and body markers `[removed]` / `[deleted]` (title kept if present)
# * de-duplicate by id (monthly windows can overlap at the edges)
# * text = title + body; length in words; AI keyword flag (same keyword idea as the sampling in Notebook 01)

# %%
AI_KW = r"(?i)\b(ai|a\.i\.|artificial intelligence|chat ?gpt|gpt-?\d|llms?|genai|generative|copilot|claude|gemini|machine learning|chatbots?|midjourney|automation)\b"
sub_map = F.create_map(*[x for s in SUBREDDITS for x in (F.lit(s.lower()), F.lit(s))])

def clean(df):
    body = F.when(F.col("selftext").rlike(r"^\s*\[(removed|deleted)\]\s*$"), F.lit("")).otherwise(F.coalesce("selftext", F.lit("")))
    return (df.withColumn("subreddit", sub_map[F.lower("subreddit")]).where(F.col("subreddit").isNotNull())
              .withColumn("title", F.coalesce("title", F.lit(""))).withColumn("body", body)
              .where((F.length(F.trim("title")) > 0) | (F.length(F.trim("body")) > 0))
              .dropDuplicates(["id"])
              .withColumn("ts", F.to_timestamp(F.from_unixtime("created_utc")))
              .withColumn("year", F.year("ts")).withColumn("month", F.date_format("ts", "yyyy-MM"))
              .withColumn("text", F.concat_ws("\n\n", "title", "body"))
              .withColumn("n_words", F.size(F.split(F.trim("text"), r"\s+")))
              .withColumn("ai_keyword", F.col("text").rlike(AI_KW).cast("int"))
              .withColumn("body_removed", F.col("selftext").rlike(r"^\s*\[(removed|deleted)\]\s*$").cast("int"))
              .select("id", "subreddit", "year", "month", "created_utc", "title", "body", "text",
                      "n_words", "ai_keyword", "body_removed", "num_comments", "score"))

posts = clean(raw)
n_clean = posts.count()
print(f"after cleaning + dedup: {n_clean:,} ({n_raw - n_clean:,} dropped)")

# %% [markdown]
# ## 3. Write Parquet partitioned by subreddit / year

# %%
PQ = str(OUT / "posts.parquet")
t0 = time.perf_counter()
posts.repartition("subreddit", "year").write.mode("overwrite").partitionBy("subreddit", "year").parquet(PQ)
t_write = time.perf_counter() - t0
pq_bytes = du(PQ)
print(f"Parquet written in {t_write:.1f}s | {pq_bytes/1e9:.2f} GB vs JSONL {raw_bytes/1e9:.2f} GB "
      f"({raw_bytes/pq_bytes:.1f}x smaller)")
posts = spark.read.parquet(PQ)

# %% [markdown]
# ## 4. Relevance filter: reproduce the 26,343 relevant posts
# The final file combines two sources:
# * `full_screen` (25,219 posts): RoBERTa (Script 2) softmax score ≥ 0.70 over the whole corpus
# * reviewed samples (1,124 posts): human / LLM-reviewed labels that override the model
#
# With `SCORES_FILE` (one RoBERTa score per post) Spark applies the 0.70 threshold itself and we compare
# the count with 25,219. Without it we still check that every final relevant id exists in the cleaned corpus.

# %%
final = (spark.read.json(FINAL_RELEVANT)
         .select(F.col("post_id").alias("id"), "label_source", "decision_method",
                 F.col("original_screening_metadata.score").alias("roberta_score")))
fin = final.groupBy("label_source").count().toPandas(); print(fin)
matched = posts.join(final, "id", "inner")
print(f"final relevant ids: {final.count():,} | found in cleaned corpus: {matched.count():,}")

if SCORES_FILE:
    scores = spark.read.json(SCORES_FILE) if SCORES_FILE.endswith("jsonl") else spark.read.parquet(SCORES_FILE)
    # expected columns: id, score  (rename here if Script 2 used other names)
    scored = posts.join(scores.select("id", F.col("score").alias("roberta_score")), "id", "left")
    n_scored = scored.where(F.col("roberta_score").isNotNull()).count()
    n_pass = scored.where(F.col("roberta_score") >= THRESHOLD).count()
    print(f"posts with a RoBERTa score: {n_scored:,} | score >= {THRESHOLD}: {n_pass:,} (Script 2 gave 25,219 in full_screen)")
else:
    print("SCORES_FILE not set: threshold reproduction skipped (minimum full_screen score in the final file:",
          final.where("label_source = 'full_screen'").agg(F.min("roberta_score")).first()[0], ")")

# %% [markdown]
# ## 5. Full-corpus aggregates (RQ3 denominator)
# Posts per subreddit-month, keyword-flagged posts, and final relevant posts → share of all posts that are AI-relevant.

# %%
rel_ids = final.select("id").withColumn("relevant", F.lit(1))
monthly = (posts.join(rel_ids, "id", "left").fillna({"relevant": 0})
           .groupBy("subreddit", "month")
           .agg(F.count("*").alias("all_posts"), F.sum("ai_keyword").alias("ai_keyword_posts"),
                F.sum("relevant").alias("relevant_posts"))
           .withColumn("relevant_share", F.col("relevant_posts") / F.col("all_posts"))
           .orderBy("subreddit", "month"))
mon = monthly.toPandas(); mon.to_csv(OUT / "monthly_counts.csv", index=False)
tot = mon.groupby("subreddit")[["all_posts", "ai_keyword_posts", "relevant_posts"]].sum()
tot["relevant_pct"] = (100 * tot.relevant_posts / tot.all_posts).round(2)
print(tot.sort_values("all_posts", ascending=False)); print("TOTAL", tot.sum(numeric_only=True).to_dict())

# %%
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, pandas as pd
mon["date"] = pd.to_datetime(mon.month)
occ = {"cscareerquestions": "Software", "ExperiencedDevs": "Software", "Accounting": "Accounting", "graphic_design": "Design",
       "UXDesign": "Design", "Lawyertalk": "Law", "LawFirm": "Law", "Teachers": "Teaching", "nursing": "Medicine", "medicine": "Medicine"}
mon["occupation"] = mon.subreddit.map(occ)
g = mon.groupby(["occupation", pd.Grouper(key="date", freq="QS")])[["all_posts", "relevant_posts"]].sum().reset_index()
g["pct"] = 100 * g.relevant_posts / g.all_posts
fig, ax = plt.subplots(figsize=(8, 4.2))
for c, (o, d) in zip(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"], g.groupby("occupation")):
    ax.plot(d.date, d.pct, lw=2, color=c, label=o)
ax.axvline(pd.Timestamp("2022-11-30"), color="#888", ls="--", lw=1); ax.text(pd.Timestamp("2022-12-15"), ax.get_ylim()[1]*0.9, "ChatGPT", fontsize=8)
ax.set_ylabel("% of all posts that are AI-and-work relevant"); ax.legend(frameon=False, ncol=3, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Share of all posts about AI and work, by occupation (quarterly)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig/relevant_share_by_occupation.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 6. Benchmarks
# ### 6.1 JSONL vs Parquet: size and query time
# Same two queries on both formats (median of 3 runs):
# * Q1 — posts per subreddit-month (touches 2 columns)
# * Q2 — AI-keyword posts in r/Accounting in 2025 (Parquet can prune to one partition directory)

# %%
def q1(df): return df.groupBy("subreddit", "month").count().collect()
def q2(df): return df.where((F.col("subreddit") == "Accounting") & (F.col("year") == 2025)).where(F.col("text").rlike(AI_KW)).count()

def from_jsonl():
    return clean(spark.read.schema(RAW_SCHEMA).json(raw_files))
t_j1, _ = timed(lambda: q1(from_jsonl())); t_j2, _ = timed(lambda: q2(from_jsonl()))
t_p1, _ = timed(lambda: q1(spark.read.parquet(PQ))); t_p2, _ = timed(lambda: q2(spark.read.parquet(PQ)))
fmt = pd.DataFrame([
    {"format": "JSONL (raw)", "size_GB": raw_bytes / 1e9, "Q1_monthly_counts_s": t_j1, "Q2_one_sub_year_s": t_j2},
    {"format": "Parquet (partitioned)", "size_GB": pq_bytes / 1e9, "Q1_monthly_counts_s": t_p1, "Q2_one_sub_year_s": t_p2}])
fmt.to_csv(OUT / "benchmarks/jsonl_vs_parquet.csv", index=False); print(fmt.round(2))

# %% [markdown]
# ### 6.2 Model features for the fit benchmarks
# Benchmark model: logistic regression (20 iterations) predicting whether a post is in the final relevant set,
# on hashed TF-IDF features of the whole cleaned corpus. It is a fast Spark stand-in for the RoBERTa filter and
# is used here to time Spark, not as the project's champion model. Features are built once and saved as Parquet.

# %%
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
FEAT = str(OUT / "features.parquet")
base = posts.join(rel_ids, "id", "left").fillna({"relevant": 0}).withColumn("label", F.col("relevant").cast("double"))
if BENCH_FRAC < 1.0:
    base = base.sampleBy("label", {0.0: BENCH_FRAC, 1.0: 1.0}, seed=42)
fpipe = Pipeline(stages=[RegexTokenizer(inputCol="text", outputCol="tok", pattern=r"\W+", minTokenLength=2),
                         StopWordsRemover(inputCol="tok", outputCol="tok2"),
                         HashingTF(inputCol="tok2", outputCol="tf", numFeatures=1 << 18),
                         IDF(inputCol="tf", outputCol="features", minDocFreq=5)])
fpipe.fit(base).transform(base).select("label", "features").write.mode("overwrite").parquet(FEAT)
n_feat = spark.read.parquet(FEAT).count(); print(f"feature rows: {n_feat:,}")
lr = LogisticRegression(maxIter=20, regParam=0.01)

# %% [markdown]
# ### 6.3 Caching: fit time with and without `.cache()`
# LR makes one pass over the data per iteration; without a cache every pass re-reads and decodes Parquet.

# %%
fe = spark.read.parquet(FEAT).repartition(N_CORES)
t_nocache, _ = timed(lambda: lr.fit(fe))
fc = spark.read.parquet(FEAT).repartition(N_CORES).cache(); fc.count()
t_cache, _ = timed(lambda: lr.fit(fc)); fc.unpersist()
cache_df = pd.DataFrame([{"setting": "no cache", "fit_s": t_nocache}, {"setting": "cache()", "fit_s": t_cache}])
cache_df.to_csv(OUT / "benchmarks/caching.csv", index=False); print(cache_df.round(2), f"speed-up {t_nocache/t_cache:.1f}x")

# %% [markdown]
# ### 6.4 Partition count
# Cached data repartitioned to 1 … 256 partitions; with N cores, about N partitions should be fastest.

# %%
rows = []
for n in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    d = spark.read.parquet(FEAT).repartition(n).cache(); d.count()
    t, _ = timed(lambda: lr.fit(d)); d.unpersist()
    rows.append({"partitions": n, "fit_s": t}); print(n, round(t, 2))
part = pd.DataFrame(rows); part.to_csv(OUT / "benchmarks/partitions.csv", index=False)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(part.partitions, part.fit_s, marker="o", lw=2, color="#257de0"); ax.set_xscale("log", base=2)
ax.axvline(N_CORES, color="#888", ls="--", lw=1); ax.text(N_CORES * 1.05, ax.get_ylim()[1] * 0.9, f"{N_CORES} cores", fontsize=8)
ax.set_xticks(part.partitions); ax.set_xticklabels(part.partitions); ax.set_xlabel("partitions"); ax.set_ylabel("LR fit time (s)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"Fit time vs partitions ({n_feat:,} posts, median of {REPEATS})", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig/partitions.png", dpi=200); plt.close(fig)

# %% [markdown]
# ### 6.5 Cores: end-to-end clean + aggregate from raw JSONL
# Restart Spark with local[k]; time reading all raw files, cleaning, de-duplicating, and the monthly aggregate.

# %%
spark.stop()
core_rows = []
for k in [c for c in [1, 2, 4, 8, 16, 32] if c <= N_CORES]:
    spark = start_spark(k, f"cores-{k}"); spark.sparkContext.setLogLevel("ERROR")
    t, _ = timed(lambda: clean(spark.read.schema(RAW_SCHEMA).json(raw_files)).groupBy("subreddit", "month").count().collect(),
                 repeats=1 if k == 1 else REPEATS)
    core_rows.append({"cores": k, "seconds": t}); print(k, round(t, 1)); spark.stop()
cores = pd.DataFrame(core_rows); cores["speedup"] = cores.seconds.iloc[0] / cores.seconds
cores.to_csv(OUT / "benchmarks/cores.csv", index=False); print(cores.round(2))
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(cores.cores, cores.speedup, marker="o", lw=2, color="#257de0", label="measured")
ax.plot(cores.cores, cores.cores, ls="--", color="#888", lw=1, label="ideal")
ax.set_xlabel("cores (local[k])"); ax.set_ylabel("speed-up vs 1 core"); ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Clean + aggregate the full raw corpus: scaling with cores", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig/cores.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 7. One-table summary for the slides

# %%
summary = {
    "raw_rows": n_raw, "clean_rows": n_clean, "raw_GB": round(raw_bytes / 1e9, 2), "parquet_GB": round(pq_bytes / 1e9, 2),
    "parquet_smaller_x": round(raw_bytes / pq_bytes, 1), "Q1_speedup_x": round(t_j1 / t_p1, 1), "Q2_speedup_x": round(t_j2 / t_p2, 1),
    "schema_inference_s": round(t_infer, 1), "cache_speedup_x": round(t_nocache / t_cache, 1),
    "best_partitions": int(part.loc[part.fit_s.idxmin(), "partitions"]),
    "partition_speedup_x_vs_1": round(part.fit_s.iloc[0] / part.fit_s.min(), 1),
    "max_core_speedup_x": round(cores.speedup.max(), 1), "cores": N_CORES,
    "final_relevant": int(tot.relevant_posts.sum()), "relevant_pct_of_all": round(100 * tot.relevant_posts.sum() / tot.all_posts.sum(), 2),
}
json.dump(summary, open(OUT / "benchmarks/summary.json", "w"), indent=1); print(json.dumps(summary, indent=1))
