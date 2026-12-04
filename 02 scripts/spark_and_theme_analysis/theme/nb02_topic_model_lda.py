# %% [markdown]
# # 02 — Topic model (LDA) on the pooled corpus, K selection, topic labels (PySpark)
#
# **Task:** fit one topic model on all 10 communities together so every community is described in the
# *same* topic space (the comparison design of Qi 2023 and of structural topic models). Then a topic's
# prevalence can be compared across communities: topics spread across many communities are
# **shared**, topics concentrated in one occupation are **occupation-specific** (notebook 03).
#
# **Inputs:** `out/posts_clean.parquet` (notebook 01)
# **Outputs:** `out/lda_k_selection.csv`, `out/doc_topics.parquet`, `out/topic_terms.csv`, `out/topic_examples.csv`
#
# K selection: documents are split 80/20 (seed 42). For each K we report held-out log-perplexity
# (lower is better) and mean UMass coherence of each topic's top-10 words on the training docs
# (higher is better). Perplexity usually keeps falling as K grows, so K is chosen where coherence
# peaks/plateaus and topics are still interpretable by a human reader.

# %%
import os, math, itertools, json
import numpy as np, pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import CountVectorizer
from pyspark.ml.clustering import LDA

spark = (SparkSession.builder.appName("ai_work_02_lda").master("local[*]")
         .config("spark.driver.memory", "5g").config("spark.sql.shuffle.partitions", "16").config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
OUT = "out"
posts = spark.read.parquet(f"{OUT}/posts_clean.parquet").where("tm_ok = 1")

# %% [markdown]
# ## 1. Document-term matrix
# vocabulary of 6,000 terms, a term must appear in ≥ 15 posts and in ≤ 40% of posts
# (so "ai" itself, which is in most posts by construction, does not become every topic's top word).

# %%
cv = CountVectorizer(inputCol="tokens_tm", outputCol="tf", vocabSize=6000, minDF=15, maxDF=0.40)
cv_model = cv.fit(posts)
vocab = cv_model.vocabulary
dtm = cv_model.transform(posts).where(F.size(F.col("tokens_tm")) > 0).cache()
print("vocab:", len(vocab), "docs:", dtm.count())
train, held = dtm.randomSplit([0.8, 0.2], seed=42)
train.cache(); held.cache()

# %% [markdown]
# ## 2. Choose K

# %%
# document frequency sets for UMass coherence (computed on training docs, driver-side; vocab is small)
tr_sets = [set(r.tf.indices.tolist()) for r in train.select("tf").collect()]
df_count = {}
for s in tr_sets:
    for i in s: df_count[i] = df_count.get(i, 0) + 1
def umass(top_ids):
    sc = []
    for a, b in itertools.combinations(range(len(top_ids)), 2):
        wi, wj = top_ids[b], top_ids[a]          # wj ranked higher
        co = sum(1 for s in tr_sets if wi in s and wj in s)
        sc.append(math.log((co + 1) / df_count.get(wj, 1)))
    return float(np.mean(sc))

RUN_SWEEP = not os.path.exists(f"{OUT}/lda_k_selection.csv")   # sweep takes ~4 min; cached after first run
rows = []
for K in ([8, 12, 16, 20, 25, 30] if RUN_SWEEP else []):
    lda = LDA(k=K, maxIter=60, optimizer="online", seed=42, featuresCol="tf",
              learningOffset=64.0, subsamplingRate=0.1, optimizeDocConcentration=True)
    m = lda.fit(train)
    lp = m.logPerplexity(held)
    tops = [r.termIndices for r in m.describeTopics(10).collect()]
    coh = np.mean([umass(t) for t in tops])
    rows.append({"K": K, "heldout_log_perplexity": lp, "umass_coherence": coh})
    print(K, round(lp, 4), round(coh, 3))
if RUN_SWEEP: pd.DataFrame(rows).to_csv(f"{OUT}/lda_k_selection.csv", index=False)
ksel = pd.read_csv(f"{OUT}/lda_k_selection.csv"); print(ksel)

# %% [markdown]
# Neither metric has an elbow: held-out perplexity and UMass both worsen smoothly as K grows
# (a known behaviour of UMass, which favours few broad topics). We therefore pick **K = 20** for
# granularity — enough to separate occupation-specific concerns — and check in notebook 03 that the
# shared vs. specific conclusions hold at K = 12 and K = 30 (sensitivity analysis).

# %% [markdown]
# ## 3. Final model on all documents (K = 20) and its robustness fits (K = 12, 30)

# %%
def fit_and_save(K, tag):
    m = LDA(k=K, maxIter=100, optimizer="online", seed=42, featuresCol="tf", learningOffset=64.0,
            subsamplingRate=0.1, optimizeDocConcentration=True).fit(dtm)
    dt = m.transform(dtm).select("post_id", "subreddit", "occupation", "year", "half", "era", "ai_type",
                                 "topicDistribution")
    to_arr = F.udf(lambda v: v.toArray().tolist(), "array<double>")
    dt = dt.withColumn("theta", to_arr("topicDistribution")).drop("topicDistribution")
    dt.write.mode("overwrite").parquet(f"{OUT}/doc_topics_{tag}.parquet")
    # topic-word matrix -> top words by probability and by lift (p(w|k)/p(w)), FREX-style
    tm = m.topicsMatrix().toArray()            # V x K, unnormalized
    beta = tm / tm.sum(axis=0, keepdims=True)
    pw = np.asarray(dtm.select("tf").rdd.map(lambda r: r.tf.toArray()).sum()); pw = pw / pw.sum()
    recs = []
    for k in range(K):
        prob_top = np.argsort(-beta[:, k])[:15]
        lift = beta[:, k] / pw
        # lift among words with reasonable probability in the topic (top 200) to avoid rare-word noise
        cand = np.argsort(-beta[:, k])[:200]
        lift_top = cand[np.argsort(-lift[cand])][:10]
        recs.append({"topic": k, "top_prob": " ".join(vocab[i] for i in prob_top),
                     "top_lift": " ".join(vocab[i] for i in lift_top)})
    pd.DataFrame(recs).to_csv(f"{OUT}/topic_terms_{tag}.csv", index=False)
    np.save(f"{OUT}/beta_{tag}.npy", beta)
    return m

m20 = fit_and_save(20, "k20")
fit_and_save(12, "k12")
fit_and_save(30, "k30")
json.dump(vocab, open(f"{OUT}/vocab.json", "w"))

# %% [markdown]
# ## 4. Representative posts per topic (for reading and naming topics — the qualitative step)
# For each topic: the 8 posts with the highest topic proportion among posts of 40–400 words.

# %%
dt = spark.read.parquet(f"{OUT}/doc_topics_k20.parquet")
txt = spark.read.parquet(f"{OUT}/posts_clean.parquet").select("post_id", "title", "body", "n_words")
ex = []
pdt = dt.join(txt, "post_id").where("n_words between 40 and 400").toPandas()
th = np.vstack(pdt.theta.values)
for k in range(th.shape[1]):
    idx = np.argsort(-th[:, k])[:8]
    for i in idx:
        r = pdt.iloc[i]
        ex.append({"topic": k, "theta": round(th[i, k], 3), "subreddit": r.subreddit, "title": r.title,
                   "body": (r.body or "")[:700].replace("\n", " ")})
pd.DataFrame(ex).to_csv(f"{OUT}/topic_examples_k20.csv", index=False)
