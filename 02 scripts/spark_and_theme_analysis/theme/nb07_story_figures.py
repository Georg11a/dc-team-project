# %% [markdown]
# # 07 — Story figures: same worry, different words; what "AI" is attached to; what changed (PySpark)
#
# **Task:** turn the topic and word statistics into a few figures that each make one point, backed by
# real post excerpts. Everything is computed with Spark from the outputs of notebooks 01, 04 and 05;
# numpy only does the small final arithmetic (log-odds, confidence intervals) and matplotlib draws.
#
# Figures (in `fig/`):
# 1. `story1_same_worry_different_words.png` — inside the career/future worry themes, the words each occupation uses
#    most distinctively (Fightin' Words z), with one real excerpt per occupation.
# 2. `story2_what_ai_is_attached_to.png` — words within ±6 tokens of an AI term, per occupation.
# 3. `story3_worry_cues.png` — among career/future worry posts, % that mention each cue (offshoring, layoffs,
#    entry-level...), with 95% Wilson intervals. This tests the impressions from figure 1 with counts.
# (A per-occupation Word2Vec figure was tried and dropped: too little text per occupation; see section 4.)
# 5. `story5_what_changed.png` — share of posts whose main theme is X, 2023 vs 2026 (Jan–Sep), per occupation.
#
# Excerpt candidates are written to `out/story_quote_candidates.csv` so a team member can swap a quote.
# Excerpts are short (≤ 28 words), never include usernames, and link back to the public post.

# %%
import os, re, json, math, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import gridspec
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import Word2Vec

spark = (SparkSession.builder.appName("ai_work_07_story").master("local[*]")
         .config("spark.driver.memory", "5g").config("spark.sql.shuffle.partitions", "16")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
OUT, FIG = "out", "fig"; os.makedirs(FIG, exist_ok=True)

OCC_ORDER = ["Software", "Accounting", "Design", "Law", "Teaching", "Medicine"]
OCC_COLOR = {"Software": "#257de0", "Accounting": "#f47230", "Design": "#00b894",
             "Law": "#d28e05", "Teaching": "#ee7fac", "Medicine": "#008a17"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "figure.facecolor": "white"})

labels = {int(k): v for k, v in json.load(open(f"{OUT}/theme_labels.json")).items()}
lab2k = {v: k for k, v in labels.items()}
dt = spark.read.parquet(f"{OUT}/doc_topics_theme.parquet")
posts = spark.read.parquet(f"{OUT}/posts_clean.parquet")
raw = spark.read.json("data/relevant_posts_final_10communities.jsonl").select("post_id", "reddit_url")
mask = json.load(open(f"{OUT}/domain_mask_terms.json")); vocab_theme = json.load(open(f"{OUT}/vocab_theme.json"))

# %% [markdown]
# ## Shared helpers
# * `fightin_words`: weighted log-odds with an informative Dirichlet prior (Monroe et al. 2008), each group vs the rest.
# * `wilson`: 95% interval for a proportion.

# %%
def fightin_words(counts, a0=200.0, min_count=8):
    """counts: pandas DataFrame terms x groups. Returns {group: DataFrame(term, z)} sorted by z."""
    C = counts.values.astype(float); tot = C.sum(1)
    alpha = a0 * tot / tot.sum() + 1e-3; a_sum = alpha.sum(); res = {}
    for j, g in enumerate(counts.columns):
        yi = C[:, j]; yj = tot - yi; ni, nj = yi.sum(), yj.sum()
        d = np.log((yi + alpha) / (ni + a_sum - yi - alpha)) - np.log((yj + alpha) / (nj + a_sum - yj - alpha))
        z = d / np.sqrt(1 / (yi + alpha) + 1 / (yj + alpha)); z[yi < min_count] = -np.inf
        res[g] = pd.DataFrame({"term": counts.index, "z": z, "n": yi}).sort_values("z", ascending=False)
    return res

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)

def excerpt(text, word, max_words=28):
    """Sentence around the first occurrence of `word` (case-insensitive), trimmed to max_words."""
    t = re.sub(r"https?://\S+", "", text or ""); t = re.sub(r"\s+", " ", t).strip()
    sents = re.split(r"(?<=[.!?])\s+", t)
    hit = next((s for s in sents if re.search(rf"\b{re.escape(word)}\b", s, re.I)), None) or (sents[0] if sents else "")
    w = hit.split()
    if len(w) > max_words:
        i = next((j for j, x in enumerate(w) if re.match(rf"\W*{re.escape(word)}\b", x, re.I)), 0)
        a = max(0, min(i - max_words // 2, len(w) - max_words)); w = (["…"] if a > 0 else []) + w[a:a + max_words] + ["…"]
    return " ".join(w)

# %% [markdown]
# ## 1. Same worry, different words
# "Career / future worry" posts = posts where the two themes *Career choices, degrees & future of the field* and
# *Doom and gloom: jobs, CEOs & the industry's future* together make up ≥ 30% of the post.
# Words are compared on the masked vocabulary (occupation-marker nouns removed), so the result is about framing,
# not about which nouns each job uses.

# %%
WORRY = [lab2k["Career choices, degrees & future of the field"], lab2k["Doom and gloom: jobs, CEOs & the industry's future"]]
worry = (dt.withColumn("worry_share", F.col("theta")[WORRY[0]] + F.col("theta")[WORRY[1]])
           .where("worry_share >= 0.30").select("post_id", "occupation", "worry_share"))
worry_tok = (worry.join(posts.select("post_id", "tokens_tm"), "post_id")
             .select("post_id", "occupation", "worry_share", F.explode("tokens_tm").alias("term"))
             .where(F.col("term").isin(vocab_theme)))
cnt = worry_tok.groupBy("term", "occupation").count().toPandas().pivot(index="term", columns="occupation", values="count").fillna(0)
n_worry = worry.groupBy("occupation").count().toPandas().set_index("occupation")["count"].reindex(OCC_ORDER)
print("career/future worry posts per occupation:\n", n_worry)
# words every occupation uses (not distinctive) + each occupation's own name for its work/people,
# which would otherwise top the list ("software", "students", "patients") without saying anything about framing
STOP_EXTRA = {"ai", "job", "jobs", "work", "career", "field", "future", "chatgpt", "llm",
              "software", "development", "developer", "developers", "tech", "computer", "web", "programming", "engineering",
              "product", "products", "design", "designer", "designers", "students", "student", "kids", "school", "class",
              "patients", "patient", "cases", "case", "practice", "law", "legal", "nursing", "nurse", "medical", "data", "science"}
cnt = cnt[[len(t) >= 3 for t in cnt.index]]          # drop 2-letter fragments ("ed", "la")
fw1 = fightin_words(cnt.drop(index=[t for t in STOP_EXTRA if t in cnt.index]))

# quote candidates: posts with the highest worry share that contain the occupation's top distinctive word
text = posts.select("post_id", "title", "body", "n_words").join(raw, "post_id")
cands = []
for o in OCC_ORDER:
    top_words = fw1[o].head(5).term.tolist()
    pdf = (worry.where(F.col("occupation") == o).join(text, "post_id").where("n_words between 30 and 400")
                .orderBy(F.desc("worry_share")).limit(400).toPandas())
    for w in top_words:
        sub = pdf[pdf.apply(lambda r: bool(re.search(rf"\b{re.escape(w)}\b", f"{r.title} {r.body}", re.I)), axis=1)].head(3)
        for _, r in sub.iterrows():
            cands.append({"occupation": o, "word": w, "worry_share": round(r.worry_share, 2), "title": r.title,
                          "excerpt": excerpt(f"{r.title}. {r.body}", w), "url": r.reddit_url})
cands = pd.DataFrame(cands); cands.to_csv(f"{OUT}/story_quote_candidates.csv", index=False)
print(cands.groupby("occupation").head(2)[["occupation", "word", "excerpt"]].to_string())

# %%
QUOTE_PICK = {}   # optional manual override: {"Accounting": row_index_in_candidates_csv, ...}
def pick_quote(o):
    if o in QUOTE_PICK: return cands.loc[QUOTE_PICK[o]]
    c = cands[(cands.occupation == o) & (cands.excerpt.str.split().str.len().between(10, 30))]
    return c.iloc[0] if len(c) else None

fig = plt.figure(figsize=(13, 8.8)); gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.75, wspace=0.35)
for i, o in enumerate(OCC_ORDER):
    ax = fig.add_subplot(gs[i // 3, i % 3]); d = fw1[o].head(6).iloc[::-1]
    ax.barh(d.term, d.z, color=OCC_COLOR[o], height=0.62)
    for y, (t, z) in enumerate(zip(d.term, d.z)): ax.text(z + 0.2, y, f"{z:.1f}", va="center", fontsize=7.5, color=INK2)
    ax.set_title(f"{o}  ·  {int(n_worry[o]):,} posts", loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10, colors=INK, length=0); ax.set_xlim(0, max(fw1[x].head(6).z.max() for x in OCC_ORDER) * 1.15)
    ax.xaxis.set_visible(False); ax.spines["bottom"].set_visible(False)
    q = pick_quote(o)
    if q is not None:
        ax.text(0, -0.10, f"“{q.excerpt}”", transform=ax.transAxes, fontsize=8, color=INK2, style="italic", va="top", wrap=True)
fig.text(0.06, 0.975, "Same worry, different words", fontsize=15, fontweight="bold", color=INK)
fig.text(0.06, 0.945, "Posts about careers and the future of the field: the words each occupation uses more than the others "
         "(Fightin' Words z-score; occupation nouns removed). Quotes are excerpts from real posts.", fontsize=9.5, color=INK2)
for ax in fig.axes:   # make room for wrapped quotes
    for t in ax.texts:
        if t.get_text().startswith("“"): t._get_wrap_line_width = lambda: ax.bbox.width * 1.05
fig.savefig(f"{FIG}/story1_same_worry_different_words.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% [markdown]
# ## 2. What "AI" is attached to in each occupation
# Words within ±6 tokens of an AI term (ai, genai, chatgpt, llm, copilot, claude, gemini, machine_learning, openai, ai_generated),
# compared across occupations with Fightin' Words. Built with Spark: posexplode the tokens, self-join on position window.

# %%
AI_TERMS = ["ai", "genai", "chatgpt", "llm", "copilot", "claude", "gemini", "machine_learning", "openai", "ai_generated"]
pos = posts.select("post_id", "occupation", F.posexplode("tokens_tm").alias("i", "w"))
ai_pos = pos.where(F.col("w").isin(AI_TERMS)).select("post_id", F.col("i").alias("j"))
ctx = (pos.join(ai_pos, "post_id").where((F.abs(F.col("i") - F.col("j")) <= 6) & (F.col("i") != F.col("j")))
          .where(~F.col("w").isin(AI_TERMS)).select("post_id", "i", "occupation", "w").dropDuplicates(["post_id", "i"]))
cnt2 = ctx.groupBy("w", "occupation").count().toPandas().pivot(index="w", columns="occupation", values="count").fillna(0)
# Without filtering, each list is just the occupation's own nouns ("legal", "students"). Remove those
# (the 643 occupation-marker words from notebook 03 + the names used in figure 1) to see the tasks and objects AI is tied to.
drop2 = set(mask) | STOP_EXTRA | {"accounting", "accountant", "accountants", "finance", "financial", "medical", "healthcare",
        "health", "medicine", "doctors", "doctor", "care", "teaching", "teachers", "teacher", "education", "lawyer", "lawyers",
        "firm", "firms", "engineer", "engineers", "ux", "ui", "designing", "nurses"}
cnt2 = cnt2[[(w not in drop2) and len(w) >= 3 for w in cnt2.index]]
fw2 = fightin_words(cnt2, a0=300, min_count=15)

fig, axes = plt.subplots(1, 6, figsize=(13, 4.2), sharex=True)
for ax, o in zip(axes, OCC_ORDER):
    d = fw2[o].head(8).iloc[::-1]
    ax.barh(d.term, d.z, color=OCC_COLOR[o], height=0.6)
    ax.set_title(o, loc="left", fontsize=10.5, fontweight="bold", color=INK)
    ax.tick_params(axis="y", labelsize=9.5, colors=INK, length=0); ax.xaxis.set_visible(False); ax.spines["bottom"].set_visible(False)
fig.suptitle("What “AI” is attached to: the words that sit next to AI terms in each occupation", x=0.01, ha="left",
             fontsize=13, fontweight="bold", color=INK, y=1.02)
fig.text(0.01, 0.955, "Words within six tokens of an AI term, ranked by how much more often each occupation uses them (Fightin' Words z); occupation names removed.",
         fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{FIG}/story2_what_ai_is_attached_to.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# %% [markdown]
# ## 3. Worry cues: counting what the words suggested
# Among career/future worry posts, the share that mention each cue (regex on the cleaned text).
# Same posts as figure 1. 95% Wilson intervals; occupations with fewer posts have wider intervals.

# %%
CUES = {
    "Offshoring or outsourcing": r"\b(offshor\w*|outsourc\w*)\b",
    "Layoffs": r"\b(layoffs?|laid off|lay off|let go)\b",
    "Entry-level / juniors": r"\b(entry level|entry|junior\w*|junior_dev|new grads?|interns?)\b",
    "Clients and pricing": r"\b(clients?|rates?|pricing|cheaper|freelanc\w*)\b",
    "Licensure / sign-off": r"\b(licen[cs]\w*|cpa|bar exam|sign off|liabilit\w*|malpractice|regulat\w*)\b",
    "Pay and money": r"\b(salary|salaries|pay|paid|wages?|income|money)\b",
    "Mental strain": r"\b(anxiety|anxious|depress\w*|stress\w*|burn\w* ?out|scared|hopeless|dread)\b",
    "Going back to school": r"\b(masters|degree|bootcamp|certificat\w*|go back to school|nursing school|retrain\w*)\b",
}
wc = worry.join(posts.select("post_id", "clean"), "post_id")
agg = wc.groupBy("occupation").agg(F.count("*").alias("n"), *[F.sum(F.col("clean").rlike(p).cast("int")).alias(c) for c, p in CUES.items()]).toPandas().set_index("occupation").reindex(OCC_ORDER)
rows = []
for c in CUES:
    for o in OCC_ORDER:
        p, lo, hi = wilson(int(agg.loc[o, c]), int(agg.loc[o, "n"])); rows.append({"cue": c, "occupation": o, "pct": p, "lo": lo, "hi": hi, "k": int(agg.loc[o, c]), "n": int(agg.loc[o, "n"])})
cue_df = pd.DataFrame(rows); cue_df.to_csv(f"{OUT}/story_worry_cues.csv", index=False)

fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharey=True)
for ax, c in zip(axes.flat, CUES):
    d = cue_df[cue_df.cue == c].set_index("occupation").reindex(OCC_ORDER)
    y = np.arange(len(OCC_ORDER))[::-1]
    ax.hlines(y, d.lo * 100, d.hi * 100, color=[OCC_COLOR[o] for o in OCC_ORDER], lw=2.2, alpha=0.45)
    ax.scatter(d.pct * 100, y, color=[OCC_COLOR[o] for o in OCC_ORDER], s=42, zorder=3, edgecolor="white", linewidth=1.2)
    top = d.pct.idxmax(); ax.text(d.loc[top, "hi"] * 100 + 1, y[OCC_ORDER.index(top)], f"{d.loc[top, 'pct']*100:.0f}%", va="center", fontsize=8, color=INK)
    ax.set_title(c, loc="left", fontsize=10, fontweight="bold", color=INK); ax.set_yticks(y); ax.set_yticklabels(OCC_ORDER)
    ax.tick_params(axis="y", colors=INK, length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlim(0, cue_df.hi.max() * 100 + 6); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
fig.suptitle("What career worry is about, by occupation", x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK, y=1.01)
fig.text(0.01, 0.955, "Share of career/future worry posts that mention each cue, with 95% intervals. "
         f"Posts per occupation: " + ", ".join(f"{o} {int(agg.loc[o,'n']):,}" for o in OCC_ORDER) + ".", fontsize=8.8, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{FIG}/story3_worry_cues.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print(cue_df.pivot(index="cue", columns="occupation", values="pct").reindex(columns=OCC_ORDER).mul(100).round(1))

# %% [markdown]
# ## 4. (Tried and dropped) per-occupation Word2Vec
# We trained one Spark Word2Vec per occupation and looked at the neighbours of "replace". With 400–9,000 posts per
# occupation the neighbours were mostly noise (e.g. "anytime", "wsj", "gonna"), so the figure is not used.
# Per-occupation embeddings need far more text; the pooled Word2Vec in notebook 05 is kept instead.

# %% [markdown]
# ## 5. What changed between 2023 and 2026
# A post's *main theme* = the theme with the largest share in it. For each occupation: % of posts whose main theme is X,
# in 2023 vs 2026 (Jan–Sep). Counting posts is easier to read than word shares.

# %%
SHOW = ["Career choices, degrees & future of the field", "Which skills to learn to stay relevant",
        "Working with AI in the daily workflow (Claude Code, context)", "Interpersonal conflict over AI use (boss, admin, students)"]
argmax = F.udf(lambda a: int(np.argmax(a)), "int")
main = dt.withColumn("main", argmax("theta")).where(F.col("year").isin(2023, 2026)).groupBy("occupation", "year", "main").count().toPandas()
tot = main.groupby(["occupation", "year"])["count"].transform("sum"); main["pct"] = 100 * main["count"] / tot
main["theme"] = main["main"].map(labels); main.to_csv(f"{OUT}/story_main_theme_2023_2026.csv", index=False)
ntot = main.groupby(["occupation", "year"])["count"].sum().unstack()

fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=False)
for ax, th in zip(axes, SHOW):
    d = main[main.theme == th].pivot(index="occupation", columns="year", values="pct").reindex(OCC_ORDER).fillna(0)
    for o in OCC_ORDER:
        a, b = d.loc[o, 2023], d.loc[o, 2026]
        ax.plot([0, 1], [a, b], color=OCC_COLOR[o], lw=2.2, marker="o", ms=5)
    ends = sorted(((d.loc[o, 2026], o) for o in OCC_ORDER)); span = ax.get_ylim()[1] - ax.get_ylim()[0]; placed = []
    for b, o in ends:                          # push labels apart so they never overlap
        y = b if not placed else max(b, placed[-1] + span * 0.065); placed.append(y)
        ax.text(1.06, y, f"{o} {b:.0f}%", va="center", fontsize=8, color=OCC_COLOR[o] if o != "Law" else "#9a6a00")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["2023", "2026*"]); ax.set_xlim(-0.15, 1.7)
    import textwrap
    ax.set_title(textwrap.fill(th.replace(" (Claude Code, context)", "").replace(" (boss, admin, students)", ""), 28),
                 loc="left", fontsize=10, fontweight="bold", color=INK)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0)); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.suptitle("What people mainly talk about, 2023 vs 2026", x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK, y=1.02)
fig.text(0.01, 0.945, "% of each occupation's posts whose main theme is the one in the panel title. "
         "*2026 = Jan–Sep. Posts 2023 / 2026: " + ", ".join(f"{o} {int(ntot.loc[o,2023])}/{int(ntot.loc[o,2026])}" for o in OCC_ORDER) + ".",
         fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f"{FIG}/story5_what_changed.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print(main[main.theme.isin(SHOW)].pivot_table(index=["theme", "occupation"], columns="year", values="pct").round(1))
