# %% [markdown]
# # 05 — Shared vs. occupation-specific themes, semantic framing, and change over time (RQ1, RQ3)
#
# **Task:** using the theme model from notebook 04 (and the pooled model from 02 as a contrast):
# 1. name the themes (qualitative step: top words + representative posts, read by the researcher);
# 2. measure each theme's prevalence in every community and classify it as **shared**,
#    **partly shared** or **occupation-specific** (entropy + concentration rule, bootstrap CIs);
# 3. **semantic framing** — for the shared themes, which words each occupation uses *inside* the theme
#    (same topic, different meaning); and which words surround "AI" itself in each occupation;
# 4. **semantic similarity** between communities (Word2Vec document embeddings, cosine of centroids);
# 5. RQ3 — volume and composition (themes, AI type) over time.
#
# **Outputs:** tables in `out/`, figures in `fig/`.

# %%
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import Word2Vec

spark = (SparkSession.builder.appName("ai_work_05").master("local[*]")
         .config("spark.driver.memory", "5g").config("spark.sql.shuffle.partitions", "16").config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
OUT, FIG = "out", "fig"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.labelcolor": "#191919",
                     "xtick.color": "#444444", "ytick.color": "#444444"})
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OCC_ORDER = ["Software", "Accounting", "Design", "Law", "Teaching", "Medicine"]
SUB_ORDER = ["cscareerquestions", "ExperiencedDevs", "Accounting", "graphic_design", "UXDesign",
             "Lawyertalk", "LawFirm", "Teachers", "nursing", "medicine"]
OCC = {"cscareerquestions": "Software", "ExperiencedDevs": "Software", "Accounting": "Accounting",
       "Teachers": "Teaching", "graphic_design": "Design", "UXDesign": "Design", "Lawyertalk": "Law",
       "LawFirm": "Law", "nursing": "Medicine", "medicine": "Medicine"}

# %% [markdown]
# ## 1. Theme labels
# Labels were written after reading each theme's top words (probability and lift) and its
# representative posts (`out/topic_examples_theme.csv`), as in Qi (2023) and most topic-model studies.
# They should be reviewed by a second team member before the paper (reflexive TA practice).

# %%
# Names come from theme_reference.json (written after reading each theme's top words and representative
# posts in the fixed-layout run of notebook 04). Each topic of the current run gets the name of the most
# similar reference theme (cosine of word distributions, one-to-one matching). Because notebook 04 now
# fixes the vocabulary order and partition layout, the same run is reproduced on any machine; the matching
# is a safety net: a topic with similarity < 0.5 is labelled UNMATCHED and must be read and named by hand.
import sys; sys.path.insert(0, ".")
from theme_match import match_theme_labels
THEME_LABELS, match_sim = match_theme_labels(np.load(f"{OUT}/beta_theme.npy"), json.load(open(f"{OUT}/vocab_theme.json")))
print(pd.DataFrame({"label": THEME_LABELS, "similarity_to_reference": match_sim}).round(2))
assert not any(v.startswith("UNMATCHED") for v in THEME_LABELS.values()), "some topics need manual names"
json.dump(THEME_LABELS, open(f"{OUT}/theme_labels.json", "w"), indent=1)
dt = spark.read.parquet(f"{OUT}/doc_topics_theme.parquet").toPandas()
TH = np.vstack(dt.theta.values); K = TH.shape[1]
subs = dt.subreddit.values

# %% [markdown]
# ## 2. Shared vs. occupation-specific
# * Community prevalence `p[c,k]` = mean theme proportion over posts in community c.
# * Occupation prevalence = mean of its two communities (Teaching and Accounting have one each),
#   so every occupation counts equally regardless of how many posts it has.
# * **Spread** = normalized Shannon entropy of the occupation prevalences (1 = perfectly even).
# * **Concentration** = the top occupation's share of the summed prevalence (uniform = 1/6 ≈ 0.17).
# * Rule: *occupation-specific* if concentration ≥ 0.40 (≥ 2.4× uniform); *shared* if spread ≥ 0.95
#   and the theme reaches ≥ half its mean prevalence in all 6 occupations; otherwise *partly shared*.
# * 95% bootstrap CIs: resample posts within each community (300 replicates).

# %%
def prevalences(th, subs_arr):
    p_sub = pd.DataFrame({s: th[subs_arr == s].mean(0) for s in SUB_ORDER}).T     # sub x K
    p_occ = p_sub.groupby(p_sub.index.map(OCC)).mean().reindex(OCC_ORDER)          # occ x K
    return p_sub, p_occ
def classify(p_occ):
    P = p_occ.values; share = P / P.sum(0, keepdims=True)
    H = -(share * np.log(share)).sum(0) / np.log(len(P))
    conc = share.max(0); floor_ok = (P >= 0.5 * P.mean(0, keepdims=True)).all(0)
    cls = np.where(conc >= 0.40, "occupation-specific", np.where((H >= 0.95) & floor_ok, "shared", "partly shared"))
    return H, conc, cls

p_sub, p_occ = prevalences(TH, subs)
H, conc, cls = classify(p_occ)
rng = np.random.default_rng(0); idx_by_sub = {s: np.where(subs == s)[0] for s in SUB_ORDER}
bootH, bootC, bootCls = [], [], []
for b in range(300):
    ii = np.concatenate([rng.choice(v, len(v)) for v in idx_by_sub.values()])
    _, po = prevalences(TH[ii], subs[ii]); h, c, cl = classify(po)
    bootH.append(h); bootC.append(c); bootCls.append(cl)
bootH, bootC, bootCls = np.array(bootH), np.array(bootC), np.array(bootCls)
summary = pd.DataFrame({
    "theme": [THEME_LABELS[k] for k in range(K)],
    "overall_prevalence": TH.mean(0),
    "spread_entropy": H, "spread_ci_lo": np.percentile(bootH, 2.5, 0), "spread_ci_hi": np.percentile(bootH, 97.5, 0),
    "top_occupation": p_occ.idxmax().values, "concentration": conc,
    "conc_ci_lo": np.percentile(bootC, 2.5, 0), "conc_ci_hi": np.percentile(bootC, 97.5, 0),
    "class": cls, "class_stability": (bootCls == cls).mean(0)})
for o in OCC_ORDER: summary[f"prev_{o}"] = p_occ.loc[o].values
summary.index.name = "k"
summary = summary.sort_values(["class", "overall_prevalence"], ascending=[True, False])
summary.to_csv(f"{OUT}/theme_shared_vs_specific.csv")
print(summary[["theme", "overall_prevalence", "spread_entropy", "top_occupation", "concentration", "class", "class_stability"]].round(3).to_string())

# %% [markdown]
# ### Contrast: the pooled model (02) without masking, at K = 12, 20, 30
# How many topics are occupation-specific when domain words are left in? This shows why the
# masked theme model is needed, and that the conclusion "the raw topic space is mostly organized by
# occupation" does not depend on K.

# %%
pooled_rows = []
for tag in ["k12", "k20", "k30"]:
    d = spark.read.parquet(f"{OUT}/doc_topics_{tag}.parquet").select("subreddit", "theta").toPandas()
    th = np.vstack(d.theta.values); _, po = prevalences(th, d.subreddit.values); h, c, cl = classify(po)
    w = th.mean(0)
    pooled_rows.append({"model": f"pooled LDA {tag.upper()}", "topics": th.shape[1],
                        "share_specific_topics": (cl == "occupation-specific").mean(),
                        "share_shared_topics": (cl == "shared").mean(),
                        "prevalence_in_specific_topics": w[cl == "occupation-specific"].sum()})
h, c, cl = H, conc, cls
pooled_rows.append({"model": "theme LDA (masked) K18", "topics": K, "share_specific_topics": (cl == "occupation-specific").mean(),
                    "share_shared_topics": (cl == "shared").mean(), "prevalence_in_specific_topics": TH.mean(0)[cl == "occupation-specific"].sum()})
pooled = pd.DataFrame(pooled_rows); pooled.to_csv(f"{OUT}/model_contrast_specificity.csv", index=False); print(pooled.round(3))

# %% [markdown]
# ### Figure: theme × community heatmap (row-normalized lift, so small communities are visible)

# %%
order = summary.index.tolist()
lift = (p_sub[order] / p_sub[order].mean(axis=0)).T                     # theme x sub
fig, ax = plt.subplots(figsize=(9.2, 6.6))
im = ax.imshow(np.log2(lift.values), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(len(SUB_ORDER))); ax.set_xticklabels(SUB_ORDER, rotation=40, ha="right")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{THEME_LABELS[k]}  [{summary.loc[k, 'class'].replace('occupation-', '')}]" for k in order])
for i, k in enumerate(order):
    for j, s in enumerate(SUB_ORDER):
        ax.text(j, i, f"{p_sub.loc[s, k]*100:.0f}", ha="center", va="center", fontsize=7,
                color="#191919" if abs(np.log2(lift.values[i, j])) < 1.3 else "white")
cb = fig.colorbar(im, ax=ax, shrink=0.6); cb.set_label("log2 lift vs. mean of communities")
ax.set_title("Theme prevalence by community\ncell = % of posts' words in the theme; color = over/under-representation", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_theme_by_community_heatmap.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 3. Semantic framing within shared themes
# For each theme classed shared or partly shared, take posts where that theme is ≥ 25% of the post and
# compare occupations with Fightin' Words on the **masked** vocabulary (occupation-marker nouns removed,
# otherwise the answer is trivially "accountants say accounting"): the same theme, but the framing words each
# occupation uses to talk about it (the "topical content" idea of structural topic models).

# %%
posts = spark.read.parquet(f"{OUT}/posts_clean.parquet").select("post_id", "occupation", "tokens_tm", "clean",
                                                               "has_gen", "has_nongen", "ai_type", "year", "half", "ts", "subreddit")
tok = posts.select("post_id", "tokens_tm").toPandas().set_index("post_id").tokens_tm
vocab_full = json.load(open(f"{OUT}/vocab.json")); vidx = {w: i for i, w in enumerate(vocab_full)}

def fw_groups(token_lists, groups, a0=200.0, min_count=5, vocab_full=vocab_full, vidx=vidx):
    G = sorted(set(groups)); C = np.zeros((len(vocab_full), len(G)))
    gi = {g: i for i, g in enumerate(G)}
    for toks, g in zip(token_lists, groups):
        for t in toks:
            j = vidx.get(t)
            if j is not None: C[j, gi[g]] += 1
    tot = C.sum(1); alpha = a0 * tot / max(tot.sum(), 1) + 1e-3; a_sum = alpha.sum(); res = {}
    for g in G:
        yi = C[:, gi[g]]; yj = tot - yi; ni, nj = yi.sum(), yj.sum()
        d = np.log((yi + alpha) / (ni + a_sum - yi - alpha)) - np.log((yj + alpha) / (nj + a_sum - yj - alpha))
        z = d / np.sqrt(1 / (yi + alpha) + 1 / (yj + alpha)); z[yi < min_count] = -np.inf
        res[g] = [vocab_full[i] for i in np.argsort(-z)[:10]]
    return res

vocab_theme = json.load(open(f"{OUT}/vocab_theme.json")); tidx = {w: i for i, w in enumerate(vocab_theme)}
framing = []
for k in summary.index[summary["class"] != "occupation-specific"]:
    sel = TH[:, k] >= 0.25
    ids = dt.post_id.values[sel]; occs = dt.occupation.values[sel]
    if sel.sum() < 200: continue
    res = fw_groups([tok[i] for i in ids], occs, vocab_full=vocab_theme, vidx=tidx)
    for o in OCC_ORDER:
        n = int((occs == o).sum())
        framing.append({"theme": THEME_LABELS[k], "occupation": o, "n_posts": n,
                        "distinctive_words": ", ".join(res.get(o, [])) if n >= 20 else "(n<20)"})
framing = pd.DataFrame(framing); framing.to_csv(f"{OUT}/theme_framing_by_occupation.csv", index=False)
print(framing.head(18).to_string())

# %% [markdown]
# ### What "AI" means in each occupation: context-window collocates
# Words within ±6 tokens of an AI term (ai, genai, chatgpt, llm, copilot, claude, gemini, ...), compared
# across occupations with Fightin' Words. This is a distributional-semantics view of the target concept.

# %%
AI_TERMS = {"ai", "genai", "chatgpt", "llm", "copilot", "claude", "gemini", "machine_learning", "openai", "ai_generated"}
ctx_lists, ctx_groups = [], []
for pid, toks, o in posts.select("post_id", "tokens_tm", "occupation").toLocalIterator():
    win = []
    for i, t in enumerate(toks):
        if t in AI_TERMS:
            win.extend(w for w in toks[max(0, i-6): i+7] if w not in AI_TERMS)
    if win: ctx_lists.append(win); ctx_groups.append(o)
ai_ctx = fw_groups(ctx_lists, ctx_groups, a0=300.0, min_count=10)
ai_ctx_df = pd.DataFrame([{"occupation": o, "words_near_AI": ", ".join(ai_ctx[o])} for o in OCC_ORDER])
ai_ctx_df.to_csv(f"{OUT}/ai_context_words_by_occupation.csv", index=False); print(ai_ctx_df.to_string())

# %% [markdown]
# ## 4. Semantic similarity between communities (Word2Vec, Spark MLlib)
# Word2Vec (100-d, window 5) trained on all posts; a post's vector is the mean of its word vectors
# (Spark's Word2VecModel.transform). Community centroid cosine similarity says how close two
# communities' AI-and-work discourse is as a whole. Nearest neighbours of key terms are also saved.
# (With GPU access on Rivanna, swap in sentence-transformer embeddings / BERTopic for a stronger check.)

# %%
w2v = Word2Vec(vectorSize=100, windowSize=5, minCount=10, maxIter=3, seed=42, inputCol="tokens_tm", outputCol="vec",
               numPartitions=2)
w2m = w2v.fit(posts)
vec = w2m.transform(posts).select("subreddit", "vec").toPandas()
V = np.vstack([v.toArray() for v in vec.vec]); V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
cent = pd.DataFrame({s: V[vec.subreddit.values == s].mean(0) for s in SUB_ORDER}).T
cn = cent.values / np.linalg.norm(cent.values, axis=1, keepdims=True)
# centre on the corpus mean first, otherwise every centroid is ~0.99 similar (the shared "AI + work" direction)
cc = cent.values - cent.values.mean(0, keepdims=True); cc = cc / np.linalg.norm(cc, axis=1, keepdims=True)
S = pd.DataFrame(cc @ cc.T, index=SUB_ORDER, columns=SUB_ORDER); S.to_csv(f"{OUT}/community_semantic_similarity.csv")
nn = {w: [r.word for r in w2m.findSynonyms(w, 12).collect()] for w in ["ai", "chatgpt", "replace", "automation", "cheating", "slop"]
      if w in set(w2m.getVectors().select("word").toPandas().word)}
json.dump(nn, open(f"{OUT}/w2v_neighbours.json", "w"), indent=1); print(nn)

fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(S.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(10)); ax.set_xticklabels(SUB_ORDER, rotation=40, ha="right"); ax.set_yticks(range(10)); ax.set_yticklabels(SUB_ORDER)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{S.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(S.values[i, j]) > 0.6 else "#191919")
fig.colorbar(im, ax=ax, shrink=0.7).set_label("cosine of mean-centred Word2Vec centroids")
ax.set_title("Semantic similarity of communities' AI-and-work discourse", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_semantic_similarity.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 5. AI type by community
# Lexicon-based (notebook 01) — report together with the validation result from human coding.

# %%
pp = posts.select("subreddit", "ai_type", "year", "half", "ts").toPandas()
at = pd.crosstab(pp.subreddit, pp.ai_type, normalize="index").reindex(SUB_ORDER)[["generative", "both", "non-generative", "unspecified"]]
at.to_csv(f"{OUT}/aitype_by_community.csv"); print(at.round(3))
fig, ax = plt.subplots(figsize=(7.6, 4.2)); left = np.zeros(len(at))
cols = {"generative": SERIES[0], "both": SERIES[6], "non-generative": SERIES[1], "unspecified": "#bdbdbd"}
for c in at.columns:
    ax.barh(range(len(at)), at[c].values, left=left, color=cols[c], edgecolor="white", linewidth=1.5, label=c)
    left += at[c].values
ax.set_yticks(range(len(at))); ax.set_yticklabels(at.index); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_title("Kind of AI discussed (lexicon tagging, first pass)", loc="left", fontsize=10, pad=24)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_aitype_by_community.png", dpi=200); plt.close(fig)

# %% [markdown]
# ## 6. RQ3 — change over time
# Data run from 2020-01 to 2026-09-30, so 2026 is 9 months: annual counts for 2026 are shown both raw
# and annualized (× 12/9). Composition is shown per half-year.

# %%
vol = pd.crosstab(pp.subreddit, pp.ts.dt.year).reindex(SUB_ORDER)
vol["2026_annualized"] = (vol[2026] * 12 / 9).round(0)
vol.to_csv(f"{OUT}/volume_by_community_year.csv"); print(vol)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
occ_year = pd.crosstab(pp.subreddit.map(OCC), pp.ts.dt.year).reindex(OCC_ORDER).astype(float)
occ_year[2026] = occ_year[2026] * 12 / 9
for i, o in enumerate(OCC_ORDER):
    ax.plot(occ_year.columns, occ_year.loc[o].values, color=SERIES[i], lw=2, marker="o", ms=4)
    ax.text(2026.1, occ_year.loc[o, 2026], o, color="#191919", va="center", fontsize=8)
ax.axvline(2022.91, color="#888888", lw=1, ls="--"); ax.text(2022.95, ax.get_ylim()[1]*0.92, "ChatGPT release", fontsize=8, color="#444444")
ax.set_ylabel("relevant posts per year (2026 annualized)"); ax.set_xlim(2019.8, 2026.9)
ax.set_title("Volume of AI-and-work posts by occupation", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_volume_by_occupation.png", dpi=200); plt.close(fig)

# theme composition over time (half-years from 2023H1, when every community has enough posts)
dt["half"] = dt["half"].astype(str); halves = sorted(h for h in dt.half.unique() if h >= "2023H1")
comp = pd.DataFrame({h: TH[dt.half.values == h].mean(0) for h in halves}, index=[THEME_LABELS[k] for k in range(K)])
comp.to_csv(f"{OUT}/theme_composition_by_halfyear.csv")
# change (2023H1 -> 2026H1, matching months) by occupation for the largest themes
chg = []
for o in OCC_ORDER:
    m0 = (dt.occupation.values == o) & (dt.half.values == "2023H1"); m1 = (dt.occupation.values == o) & (dt.half.values == "2026H1")
    for k in range(K):
        chg.append({"occupation": o, "theme": THEME_LABELS[k], "share_2023H1": TH[m0, k].mean(), "share_2026H1": TH[m1, k].mean(),
                    "n_2023H1": int(m0.sum()), "n_2026H1": int(m1.sum())})
chg = pd.DataFrame(chg); chg["change_pp"] = (chg.share_2026H1 - chg.share_2023H1) * 100
chg.to_csv(f"{OUT}/theme_change_2023H1_2026H1.csv", index=False)
print(chg.sort_values("change_pp").groupby("occupation").apply(lambda d: pd.concat([d.head(2), d.tail(2)]))[["theme", "change_pp", "n_2023H1", "n_2026H1"]].round(1))

fig, ax = plt.subplots(figsize=(8.6, 5.6))
show = comp.loc[comp.mean(axis=1).sort_values(ascending=False).index[:8]]
for i, (name, row) in enumerate(show.iterrows()):
    ax.plot(range(len(halves)), row.values * 100, color=SERIES[i], lw=2, marker="o", ms=4, label=name)
ax.set_xticks(range(len(halves))); ax.set_xticklabels([h + ("*" if h == "2026H2" else "") for h in halves]); ax.set_ylabel("% of words in all posts")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax.set_title("Composition of AI-and-work discussion over time (8 largest themes)", loc="left", fontsize=10)
ax.text(0, -0.12, "* 2026H2 covers Jul–Sep 2026 only. Pooled across communities, so larger communities weigh more.", transform=ax.transAxes, fontsize=7.5, color="#666666")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_theme_composition_time.png", dpi=200); plt.close(fig)

at_t = pd.crosstab(pp.half.astype(str), pp.ai_type, normalize="index")
at_t = at_t.loc[[h for h in at_t.index if h >= "2022H1"]]; at_t.to_csv(f"{OUT}/aitype_by_halfyear.csv"); print(at_t.round(3))

# %% [markdown]
# ## 7. Data-quality audit flags for the team (not removed here — relevance labels are the team's)

# %%
full = spark.read.parquet(f"{OUT}/posts_clean.parquet").select("post_id", "subreddit", "title", "body", "clean", "no_ai_term").toPandas()
full["dup_key"] = (full.title.fillna("").str.lower().str.strip() + "||" + full.body.fillna("").str.lower().str.strip().str[:300])
dups = full[full.duplicated("dup_key", keep=False)]
illus = full[(full.subreddit == "graphic_design") & full.clean.str.contains(r"\b(?:illustrator|eps|svg|pdf|file|files|vector)\b")
             & ~full.clean.str.contains(r"\b(?:chatgpt|genai|llm|generat\w*|midjourney|firefly|ai_generated|ai art|ai tools?|ai image\w*|artificial|prompt\w*|replace\w*)\b")]
audit = pd.DataFrame([
    {"flag": "no explicit AI term in text", "posts": int(full.no_ai_term.sum())},
    {"flag": "duplicate/cross-posted (same title + body start)", "posts": len(dups), "distinct_texts": dups.dup_key.nunique()},
    {"flag": "graphic_design: likely '.ai' Illustrator-file sense, no genAI cue", "posts": len(illus)},
    {"flag": "body removed by moderator / deleted", "posts": int(full.body.fillna("").str.contains(r"\[\s*(?:removed|deleted)", regex=True).sum())},
])
audit.to_csv(f"{OUT}/data_quality_audit.csv", index=False); print(audit)
illus[["post_id", "title"]].to_csv(f"{OUT}/audit_illustrator_file_sense.csv", index=False)
