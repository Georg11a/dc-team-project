# %% [markdown]
# # 03 — Distinctive vocabulary per community and occupation ("Fightin' Words", PySpark + numpy)
#
# **Task:** find the words that most distinguish each community's AI-and-work posts from all other
# communities, using the weighted log-odds ratio with an informative Dirichlet prior
# (Monroe, Colaresi & Quinn 2008). Unlike raw frequency or TF-IDF it does not let rare words dominate,
# and the z-score tells how much evidence there is for each word.
#
# These words serve two purposes:
# 1. RQ1 result: what each occupation talks about that others don't.
# 2. Input to notebook 04: the strongest occupation-marker words are masked before a second topic
#    model, so that the second model finds cross-cutting *themes about AI and work* instead of
#    re-discovering the occupations (which the pooled model in 02 mostly does).
#
# **Outputs:** `out/fightin_words_occupation.csv`, `out/fightin_words_subreddit.csv`, `out/domain_mask_terms.json`

# %%
import json, numpy as np, pandas as pd
from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder.appName("ai_work_03_fw").master("local[*]")
         .config("spark.driver.memory", "5g").config("spark.sql.shuffle.partitions", "16").config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
OUT = "out"
posts = spark.read.parquet(f"{OUT}/posts_clean.parquet").where("tm_ok = 1")
vocab = json.load(open(f"{OUT}/vocab.json"))
vset = spark.createDataFrame([(w,) for w in vocab], ["term"])

# %%
def counts_by(group_col):
    c = (posts.select(group_col, F.explode("tokens_tm").alias("term"))
              .join(F.broadcast(vset), "term")
              .groupBy(group_col, "term").count().toPandas())
    return c.pivot(index="term", columns=group_col, values="count").fillna(0).reindex(vocab).fillna(0)

def fightin_words(C, a0=500.0):
    """C: terms x groups count matrix. Each group vs. all other groups, informative Dirichlet prior
    alpha_w = a0 * (background share of w). Returns long table with z-scores."""
    tot = C.sum(axis=1).values
    alpha = a0 * tot / tot.sum(); a_sum = alpha.sum()
    out = []
    for g in C.columns:
        y_i = C[g].values; y_j = tot - y_i
        n_i, n_j = y_i.sum(), y_j.sum()
        d = (np.log((y_i + alpha) / (n_i + a_sum - y_i - alpha))
             - np.log((y_j + alpha) / (n_j + a_sum - y_j - alpha)))
        var = 1.0 / (y_i + alpha) + 1.0 / (y_j + alpha)
        z = d / np.sqrt(var)
        out.append(pd.DataFrame({"group": g, "term": C.index, "z": z, "count_in_group": y_i}))
    return pd.concat(out)

C_occ = counts_by("occupation"); C_sub = counts_by("subreddit")
fw_occ = fightin_words(C_occ); fw_sub = fightin_words(C_sub)
fw_occ.sort_values(["group", "z"], ascending=[True, False]).to_csv(f"{OUT}/fightin_words_occupation.csv", index=False)
fw_sub.sort_values(["group", "z"], ascending=[True, False]).to_csv(f"{OUT}/fightin_words_subreddit.csv", index=False)
for g, d in fw_occ.groupby("group"):
    print(g, ":", ", ".join(d.nlargest(25, "z").term))

# %% [markdown]
# ## Domain-marker terms to mask in notebook 04
# A term is an occupation marker if it is strongly over-represented in one occupation (z > 6) *and*
# that occupation accounts for > 60% of its *size-normalized* use (rate per 1,000 tokens in each
# occupation, so Software's larger volume doesn't make every common word look like a software word).
# Words that carry themes about AI and work (cheating, hiring, layoffs, bubble...) are kept even if
# one occupation uses them most, because they are exactly what we want topics to pick up.

# %%
rate = C_occ / C_occ.sum(axis=0)
share = rate.div(rate.sum(axis=1).replace(0, 1), axis=0)
mask = set()
for g in C_occ.columns:
    d = fw_occ[fw_occ.group == g].set_index("term")
    cand = d.index[(d.z > 6) & (share[g].reindex(d.index) > 0.6)]
    mask |= set(cand)
# keep AI-technology words in the vocabulary even if one occupation uses them most
KEEP = {"ai", "chatgpt", "llm", "genai", "copilot", "claude", "gemini", "agent", "agents", "agentic",
        "prompt", "prompting", "midjourney", "firefly", "ai_generated", "vibe_coding", "automation",
        "automate", "automated", "tools", "tool", "jobs", "job", "career", "replace", "replaced", "replacing",
        "cheat", "cheated", "cheating", "plagiarism", "hiring", "hire", "hired", "layoffs", "laid", "offshoring", "outsourcing",
        "entry", "junior", "junior_dev", "bubble", "agi", "ceo", "ceos", "management", "productivity", "candidates",
        "applicants", "ats", "interview", "interviews", "resume", "ethics", "ethical", "privacy", "liability", "accuracy",
        "errors", "hallucinate", "hallucination", "hallucinations", "hallucinated", "juniors", "detection", "students", "patients", "clients",
        "learn", "learning", "skills", "future", "cheating", "slop", "detector", "detectors", "machine_learning"}
mask -= KEEP
json.dump(sorted(mask), open(f"{OUT}/domain_mask_terms.json", "w"))
print("masked terms:", len(mask))
