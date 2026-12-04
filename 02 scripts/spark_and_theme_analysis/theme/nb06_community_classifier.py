# %% [markdown]
# # 06 — Supervised check of RQ1: how distinguishable is each community's AI-and-work discussion? (PySpark ML)
#
# **Task:** predict which of the 10 communities a relevant post came from, using only its text.
# If a community's posts are easy to identify, its AI discussion is occupation-specific; where the
# classifier confuses communities, their discussions overlap. The per-class F1 and the confusion matrix
# are the quantitative counterpart of the shared/specific analysis in notebook 05.
# (The course's main classification task — relevance, RQ2 — is in the team's relevance notebooks.)
#
# Models (all Spark ML; class weights computed on the training set only):
# * **Benchmark** — multinomial logistic regression on 19 features: 18 theme proportions from a
#   masked-vocabulary LDA (fit on training posts only) + log post length.
# * **Model 2** — elastic-net multinomial logistic regression on TF-IDF (8,000 terms).
# * **Model 3** — random forest on the 1,000 most informative TF-IDF terms (ANOVA F-test selection, fit on train) + the 19 benchmark features.
#
# Split: stratified 80/20 train/test by community (seed 42); the test set is used once, at the end.
# Hyperparameters: 3-fold cross-validation on the training set (macro F1).

# %%
import os, json, time, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (CountVectorizer, IDF, StopWordsRemover, StringIndexer, VectorAssembler,
                                UnivariateFeatureSelector, StandardScaler)
from pyspark.ml.clustering import LDA
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

spark = (SparkSession.builder.appName("ai_work_06_clf").master("local[*]")
         .config("spark.driver.memory", "5g").config("spark.sql.shuffle.partitions", "16").config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
OUT, FIG = "out", "fig"
SUB_ORDER = ["cscareerquestions", "ExperiencedDevs", "Accounting", "graphic_design", "UXDesign",
             "Lawyertalk", "LawFirm", "Teachers", "nursing", "medicine"]
OCC = {"cscareerquestions": "Software", "ExperiencedDevs": "Software", "Accounting": "Accounting", "Teachers": "Teaching",
       "graphic_design": "Design", "UXDesign": "Design", "Lawyertalk": "Law", "LawFirm": "Law", "nursing": "Medicine", "medicine": "Medicine"}

# %% [markdown]
# ## 1. Data, label, split

# %%
mask = json.load(open(f"{OUT}/domain_mask_terms.json"))
df = (spark.read.parquet(f"{OUT}/posts_clean.parquet").where("tm_ok = 1")
      .select("post_id", "subreddit", "tokens_tm", "n_words")
      .withColumn("log_len", F.log1p("n_words")))
df = StopWordsRemover(inputCol="tokens_tm", outputCol="tokens_theme", stopWords=mask).transform(df)
lab = StringIndexer(inputCol="subreddit", outputCol="label", stringOrderType="alphabetAsc").fit(df)
df = lab.transform(df); LABELS = lab.labels
fractions = {s: 0.8 for s in LABELS}
train = df.sampleBy("subreddit", fractions, seed=42)
test = df.join(train.select("post_id"), "post_id", "left_anti")
# class weights on TRAIN only: w_c = N / (C * n_c)
cnt = {r.subreddit: r["count"] for r in train.groupBy("subreddit").count().collect()}
N, C = sum(cnt.values()), len(cnt)
wmap = F.create_map(*[F.lit(x) for s, n in cnt.items() for x in (s, N / (C * n))])
train = train.withColumn("w", wmap[F.col("subreddit")])
print("train", train.count(), "test", test.count())
print(pd.Series(cnt).sort_values())

# %% [markdown]
# ## 2. Feature pipeline (fit on training posts only, then applied to test)

# %%
feat = Pipeline(stages=[
    CountVectorizer(inputCol="tokens_tm", outputCol="tf", vocabSize=8000, minDF=5),
    IDF(inputCol="tf", outputCol="tfidf"),
    CountVectorizer(inputCol="tokens_theme", outputCol="tf_theme", vocabSize=5000, minDF=15, maxDF=0.4),
    LDA(k=18, maxIter=60, optimizer="online", seed=42, featuresCol="tf_theme", topicDistributionCol="themes",
        subsamplingRate=0.1, learningOffset=64.0, optimizeDocConcentration=True),
    VectorAssembler(inputCols=["themes", "log_len"], outputCol="bench_raw"),
    StandardScaler(inputCol="bench_raw", outputCol="bench", withMean=True, withStd=True),
    UnivariateFeatureSelector(featuresCol="tfidf", outputCol="tfidf_sel", labelCol="label", selectionMode="numTopFeatures")
        .setFeatureType("continuous").setLabelType("categorical").setSelectionThreshold(1000),
    VectorAssembler(inputCols=["tfidf_sel", "bench"], outputCol="rf_feats"),
])
t0 = time.time(); fm = feat.fit(train)
cols = ["post_id", "subreddit", "label", "w", "bench", "tfidf", "rf_feats"]
trf = fm.transform(train).select(*cols).cache(); tef = fm.transform(test).select(*[c for c in cols if c != "w"]).cache()
print("features fit in", round(time.time() - t0), "s;", trf.count(), tef.count())

# %% [markdown]
# ## 3. Models with 3-fold CV

# %%
ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")   # weighted F1 used by CV
def cv_fit(est, grid, name):
    t = time.time()
    cv = CrossValidator(estimator=est, estimatorParamMaps=grid, evaluator=ev, numFolds=3, seed=42, parallelism=1)
    m = cv.fit(trf)
    rows = []
    for pm, metric in zip(grid, m.avgMetrics):
        rows.append({**{p.name: v for p, v in pm.items()}, "cv_weighted_f1": metric, "model": name})
    print(name, "CV done in", round(time.time() - t), "s")
    return m, pd.DataFrame(rows)

bench = LogisticRegression(featuresCol="bench", labelCol="label", weightCol="w", family="multinomial", maxIter=200)
g_b = ParamGridBuilder().addGrid(bench.regParam, [0.0, 0.01, 0.1]).build()
m_b, cv_b = cv_fit(bench, g_b, "Benchmark LR (themes + length)")

lr = LogisticRegression(featuresCol="tfidf", labelCol="label", weightCol="w", family="multinomial", maxIter=100)
g_lr = (ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.05, 0.2])
        .addGrid(lr.elasticNetParam, [0.0, 0.5]).build())
m_lr, cv_lr = cv_fit(lr, g_lr, "Elastic-net LR (TF-IDF)")

rf = RandomForestClassifier(featuresCol="rf_feats", labelCol="label", weightCol="w", seed=42,
                            featureSubsetStrategy="sqrt", subsamplingRate=0.8, maxBins=32)
g_rf = (ParamGridBuilder().addGrid(rf.numTrees, [100, 200]).addGrid(rf.maxDepth, [10, 20]).build())
m_rf, cv_rf = cv_fit(rf, g_rf, "Random forest (selected TF-IDF + themes)")
cv_all = pd.concat([cv_b, cv_lr, cv_rf]); cv_all.to_csv(f"{OUT}/clf_cv_results.csv", index=False); print(cv_all.round(4).to_string())

# %% [markdown]
# ## 4. Test-set evaluation (used once)
# Accuracy, macro and weighted precision/recall/F1, one-vs-rest macro AUROC, confusion matrix,
# plus *occupation-level* accuracy (a prediction into the sister community of the same occupation counts as correct).

# %%
res, preds = [], {}
for name, m in [("Benchmark LR (themes + length)", m_b), ("Elastic-net LR (TF-IDF)", m_lr),
                ("Random forest (selected TF-IDF + themes)", m_rf)]:
    p = m.bestModel.transform(tef).select("label", "prediction", "probability").toPandas()
    y, yhat = p.label.values.astype(int), p.prediction.values.astype(int)
    P = np.vstack([v.toArray() for v in p.probability])
    rep = classification_report(y, yhat, output_dict=True, zero_division=0)
    occ_y = np.array([OCC[LABELS[i]] for i in y]); occ_hat = np.array([OCC[LABELS[i]] for i in yhat])
    res.append({"model": name, "accuracy": rep["accuracy"], "macro_precision": rep["macro avg"]["precision"],
                "macro_recall": rep["macro avg"]["recall"], "macro_f1": rep["macro avg"]["f1-score"],
                "weighted_f1": rep["weighted avg"]["f1-score"],
                "macro_auroc_ovr": roc_auc_score(y, P, multi_class="ovr", average="macro"),
                "occupation_level_accuracy": (occ_y == occ_hat).mean(),
                "best_params": json.dumps({p_.name: v for p_, v in m.bestModel.extractParamMap().items()
                                           if p_.name in ("regParam", "elasticNetParam", "numTrees", "maxDepth")})})
    preds[name] = (y, yhat, rep)
test_res = pd.DataFrame(res); test_res.to_csv(f"{OUT}/clf_test_metrics.csv", index=False); print(test_res.round(3).to_string())
champ = test_res.sort_values("macro_f1", ascending=False).model.iloc[0]; print("champion:", champ)
y, yhat, rep = preds[champ]
per_class = pd.DataFrame({LABELS[i]: rep[str(i)] for i in range(len(LABELS))}).T.reindex(SUB_ORDER)
per_class.to_csv(f"{OUT}/clf_champion_per_class.csv"); print(per_class.round(3))

# %%
order_idx = [LABELS.index(s) for s in SUB_ORDER]
cm = confusion_matrix(y, yhat, labels=order_idx); cmn = cm / cm.sum(1, keepdims=True)
pd.DataFrame(cm, index=SUB_ORDER, columns=SUB_ORDER).to_csv(f"{OUT}/clf_champion_confusion.csv")
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(10)); ax.set_xticklabels(SUB_ORDER, rotation=40, ha="right"); ax.set_yticks(range(10)); ax.set_yticklabels(SUB_ORDER)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{cmn[i, j]*100:.0f}", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > 0.5 else "#191919")
ax.set_xlabel("predicted community"); ax.set_ylabel("true community")
fig.colorbar(im, ax=ax, shrink=0.7).set_label("row %")
ax.set_title(f"Confusion matrix, champion model (test set)\n{champ}", loc="left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_confusion_champion.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 5. Sensitivity analysis of the champion
# Cross-validated weighted F1 across the hyperparameter grid (already computed in step 3).

# %%
fig, ax = plt.subplots(figsize=(6.2, 3.6))
if champ.startswith("Elastic"):
    for i, (en, d) in enumerate(cv_lr.groupby("elasticNetParam")):
        ax.plot(d.regParam, d.cv_weighted_f1, marker="o", lw=2, color=["#257de0", "#f47230"][i], label=f"elasticNetParam = {en}")
    ax.set_xscale("log"); ax.set_xlabel("regParam (λ)")
else:
    for i, (nt, d) in enumerate(cv_rf.groupby("numTrees")):
        ax.plot(d.maxDepth, d.cv_weighted_f1, marker="o", lw=2, color=["#257de0", "#f47230"][i], label=f"numTrees = {nt}")
    ax.set_xlabel("maxDepth")
ax.set_ylabel("3-fold CV weighted F1"); ax.legend(frameon=False)
ax.set_title("Champion sensitivity to hyperparameters", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_champion_sensitivity.png", dpi=200); plt.close(fig)

# most predictive terms of the champion LR per community (interpretable check against Fightin' Words)
if champ.startswith("Elastic"):
    vocab = fm.stages[0].vocabulary; W = m_lr.bestModel.coefficientMatrix.toArray()
    top = {LABELS[i]: ", ".join(vocab[j] for j in np.argsort(-W[i])[:12]) for i in range(len(LABELS))}
    pd.Series(top).reindex(SUB_ORDER).to_csv(f"{OUT}/clf_lr_top_terms.csv"); print(pd.Series(top).reindex(SUB_ORDER).to_string())
