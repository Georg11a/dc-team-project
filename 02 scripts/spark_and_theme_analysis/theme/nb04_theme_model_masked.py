# %% [markdown]
# # 04 — Cross-occupation theme model: LDA after masking occupation-marker words (PySpark)
#
# **Why a second model?** In the pooled model (02) most topics simply re-discover the occupations
# (a "teaching" topic, a "law" topic...), because domain vocabulary is the largest source of variation.
# Following the logic of structural topic models (Roberts et al. 2014), which separate *what is talked
# about* from *the words a group uses to talk about it*, we remove the 640-odd words that mark a single
# occupation (notebook 03) and refit. The remaining vocabulary — AI tools, jobs, hiring, quality,
# cheating, management, emotions, money — lets topics form around **themes about AI and work** that
# can occur in any occupation. Shared vs. specific is then measured on these themes (notebook 05).
#
# **Outputs:** `out/doc_topics_theme.parquet`, `out/topic_terms_theme.csv`, `out/topic_examples_theme.csv`,
# `out/theme_k_selection.csv`

# %%
import os, json, math, itertools, numpy as np, pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import CountVectorizer, StopWordsRemover
from pyspark.ml.clustering import LDA

spark = (SparkSession.builder.appName("ai_work_04_theme").master("local[*]")
         .config("spark.driver.memory", "5g").config("spark.sql.shuffle.partitions", "16").config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
OUT = "out"
mask = json.load(open(f"{OUT}/domain_mask_terms.json"))
posts = spark.read.parquet(f"{OUT}/posts_clean.parquet").where("tm_ok = 1")
posts = StopWordsRemover(inputCol="tokens_tm", outputCol="tokens_theme", stopWords=mask).transform(posts)
posts = posts.where(F.size("tokens_theme") >= 5)

# Vocabulary built explicitly and sorted by (document frequency desc, word asc), so it is identical on
# every machine (CountVectorizer breaks frequency ties arbitrarily). Same rules: df >= 15, df <= 40% of posts.
from pyspark.ml.feature import CountVectorizerModel
n_docs = posts.count()
dfreq = (posts.select("post_id", F.explode(F.array_distinct("tokens_theme")).alias("w"))
              .groupBy("w").count().where((F.col("count") >= 15) & (F.col("count") <= 0.40 * n_docs))
              .orderBy(F.desc("count"), F.asc("w")).limit(5000))
vocab = [r.w for r in dfreq.collect()]
cvm = CountVectorizerModel.from_vocabulary(vocab, inputCol="tokens_theme", outputCol="tf")
# Fixed layout: 16 partitions sorted by post id, so the LDA result does not depend on how many
# cores the machine has (Spark's online LDA samples mini-batches per partition).
dtm = cvm.transform(posts).repartition(16, "post_id").sortWithinPartitions("post_id").cache()
print("docs:", dtm.count(), "vocab:", len(vocab))
json.dump(vocab, open(f"{OUT}/vocab_theme.json", "w"))

# %% [markdown]
# ## K selection (held-out perplexity, UMass coherence, topic diversity)
# Topic diversity = share of unique words among all topics' top-10 words (Dieng et al. 2020);
# low diversity means topics repeat each other.

# %%
train, held = dtm.randomSplit([0.8, 0.2], seed=42)
tr_sets = [set(r.tf.indices.tolist()) for r in train.select("tf").collect()]
dfc = {}
for s in tr_sets:
    for i in s: dfc[i] = dfc.get(i, 0) + 1
def umass(t):
    return float(np.mean([math.log((sum(1 for s in tr_sets if t[b] in s and t[a] in s) + 1) / dfc.get(t[a], 1))
                          for a, b in itertools.combinations(range(len(t)), 2)]))
def make_lda(K, iters):
    return LDA(k=K, maxIter=iters, optimizer="online", seed=42, featuresCol="tf", learningOffset=64.0,
               subsamplingRate=0.1, optimizeDocConcentration=True)
if not os.path.exists(f"{OUT}/theme_k_selection.csv"):
    rows = []
    for K in [10, 14, 18, 22]:
        m = make_lda(K, 60).fit(train)
        tops = [r.termIndices for r in m.describeTopics(10).collect()]
        rows.append({"K": K, "heldout_log_perplexity": m.logPerplexity(held),
                     "umass_coherence": np.mean([umass(t) for t in tops]),
                     "topic_diversity": len(set(sum(tops, []))) / (10 * K)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(f"{OUT}/theme_k_selection.csv", index=False)
print(pd.read_csv(f"{OUT}/theme_k_selection.csv"))

# %% [markdown]
# ## Final theme model

# %%
K_THEME = int(os.environ.get("K_THEME", 18))
m = make_lda(K_THEME, 100).fit(dtm)
m.write().overwrite().save(f"{OUT}/lda_theme_model")      # reuse later with LocalLDAModel.load
to_arr = F.udf(lambda v: v.toArray().tolist(), "array<double>")
dt = (m.transform(dtm).withColumn("theta", to_arr("topicDistribution"))
        .select("post_id", "subreddit", "occupation", "year", "half", "era", "ai_type", "theta"))
dt.write.mode("overwrite").parquet(f"{OUT}/doc_topics_theme.parquet")
tm = m.topicsMatrix().toArray(); beta = tm / tm.sum(axis=0, keepdims=True); np.save(f"{OUT}/beta_theme.npy", beta)
pw = np.asarray(dtm.select("tf").rdd.map(lambda r: r.tf.toArray()).sum()); pw = pw / pw.sum()
recs = []
for k in range(K_THEME):
    cand = np.argsort(-beta[:, k])[:200]
    lift_top = cand[np.argsort(-(beta[cand, k] / pw[cand]))][:10]
    recs.append({"topic": k, "top_prob": " ".join(vocab[i] for i in np.argsort(-beta[:, k])[:15]),
                 "top_lift": " ".join(vocab[i] for i in lift_top)})
pd.DataFrame(recs).to_csv(f"{OUT}/topic_terms_theme.csv", index=False)

# representative posts: top-6 by theta, at most 2 per subreddit so examples show the theme's spread
txt = spark.read.parquet(f"{OUT}/posts_clean.parquet").select("post_id", "title", "body", "n_words")
pdt = dt.join(txt, "post_id").where("n_words between 40 and 400").toPandas()
th = np.vstack(pdt.theta.values); ex = []
for k in range(K_THEME):
    used = {}
    for i in np.argsort(-th[:, k]):
        r = pdt.iloc[i]
        if used.get(r.subreddit, 0) >= 2: continue
        used[r.subreddit] = used.get(r.subreddit, 0) + 1
        ex.append({"topic": k, "theta": round(th[i, k], 3), "subreddit": r.subreddit, "title": r.title,
                   "body": (r.body or "")[:600].replace("\n", " ")})
        if sum(used.values()) >= 8: break
pd.DataFrame(ex).to_csv(f"{OUT}/topic_examples_theme.csv", index=False)
