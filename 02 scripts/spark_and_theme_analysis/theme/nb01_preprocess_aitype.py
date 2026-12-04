# %% [markdown]
# # 01 — Data import, preprocessing, and AI-type tagging (PySpark)
#
# **Task:** load the 26,343 posts that the relevance classifier (RQ2) marked as relevant,
# clean and tokenize the text, and tag each post with the kind of AI it talks about
# (generative / non-generative / unspecified), following the project's broad AI definition.
#
# **Inputs:** `data/relevant_posts_final_10communities.jsonl`
# **Outputs:** `out/posts_clean.parquet` (one row per post, tokens + AI-type flags),
# `out/aitype_validation_sample.csv` (stratified sample for human coding of the AI-type rules)
#
# AI definition used throughout (project codebook):
# * **Generative AI** — produces text, code, images, audio or video (ChatGPT, Claude, Gemini, Copilot,
#   coding agents, ambient clinical scribes, image/video/voice generators).
# * **Non-generative AI** — recognizes, detects, classifies, predicts or recommends (imaging models,
#   deterioration-risk prediction, fraud/anomaly detection, AI resume screening, speech/face recognition,
#   AI-text detectors).
# * **AI of unspecified kind** — mentions "AI" without saying what the technology does.
# * Ordinary software/automation not described as AI is **not** AI (it was screened out upstream).

# %%
import os, re, json
from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover

spark = (SparkSession.builder.appName("ai_work_01_preprocess")
         .master("local[*]")
         .config("spark.driver.memory", "5g")
         .config("spark.sql.shuffle.partitions", "16")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
DATA = "data/relevant_posts_final_10communities.jsonl"
OUT = "out"; os.makedirs(OUT, exist_ok=True)

# %% [markdown]
# ## 1. Import and keep only the fields we need

# %%
raw = spark.read.json(DATA)
df = raw.select("post_id", "subreddit", "title", "body", "text", "created_utc", "date",
                "label_source", "decision_method")
print("rows:", df.count(), "| distinct post_id:", df.select("post_id").distinct().count())

# Occupation groups: the 10 subreddits map onto 5 occupations (two communities each).
OCC = {"cscareerquestions": "Software", "ExperiencedDevs": "Software",
       "Accounting": "Accounting", "Teachers": "Teaching",
       "graphic_design": "Design", "UXDesign": "Design",
       "Lawyertalk": "Law", "LawFirm": "Law",
       "nursing": "Medicine", "medicine": "Medicine"}
occ_map = F.create_map(*[F.lit(x) for kv in OCC.items() for x in kv])
df = (df.withColumn("occupation", occ_map[F.col("subreddit")])
        .withColumn("ts", F.to_timestamp("date"))
        .withColumn("year", F.year("ts"))
        .withColumn("half", F.concat_ws("H", F.year("ts"), F.when(F.month("ts") <= 6, 1).otherwise(2)))
        .withColumn("era", F.when(F.col("ts") < F.lit("2022-11-30"), "pre-ChatGPT").otherwise("post-ChatGPT")))

# %% [markdown]
# ## 2. Text cleaning
# * drop URLs, markdown, Reddit artifacts ("[removed]", "[deleted]"), numbers
# * normalize AI surface forms so that variants count as one term (e.g. "Chat GPT" → `chatgpt`, "A.I." → `ai`, "LLMs" → `llm`)
# * flag very short posts (feature engineering: length in words)

# %%
NORMALIZE = [
    (r"https?://\S+|www\.\S+", " "),
    (r"\[(removed|deleted)\]", " "),
    (r"&amp;|&gt;|&lt;|&#x200b;", " "),
    (r"\bchat[\s\-]?gpt\b", " chatgpt "),
    (r"\bgpt[\s\-]?[345](\.\d)?[o]?\b", " chatgpt "),
    (r"\ba\.i\.?(?=\W)", " ai "),
    (r"\bartificial intelligence\b", " ai "),
    (r"\bgen[\s\-]?ai\b|\bgenerative ai\b", " genai "),
    (r"\bllms\b|\blarge language models?\b", " llm "),
    (r"\bmachine learning\b", " machine_learning "),
    (r"\bdeep learning\b", " deep_learning "),
    (r"\bai[\s\-]generated\b", " ai_generated "),
    (r"\bvibe[\s\-]?cod(e|ing|ed|er|ers)\b", " vibe_coding "),
    (r"\bco[\s\-]?pilot\b", " copilot "),
    (r"\bmid[\s\-]?journey\b", " midjourney "),
    (r"\bstable diffusion\b", " stable_diffusion "),
    (r"\bdall[\s\-]?e\b", " dalle "),
    (r"\bjunior devs?\b", " junior_dev "),
    (r"\bjob market\b", " job_market "),
    (r"\bno[\s\-]code\b", " no_code "),
    (r"\bclaude code\b", " claude_code "),
]
col = F.lower(F.col("text"))
for pat, rep in NORMALIZE:
    col = F.regexp_replace(col, pat, rep)
col = F.regexp_replace(col, r"[’']", "")            # don't -> dont
col = F.regexp_replace(col, r"[^a-z_\s]", " ")       # letters + our underscore compounds only
col = F.regexp_replace(col, r"\s+", " ")
df = df.withColumn("clean", F.trim(col)).withColumn("n_words", F.size(F.split("clean", " ")))

# %% [markdown]
# ## 3. Tokenize and remove stopwords
# Spark's English stopword list plus Reddit filler words and words that appear in nearly every
# post because of how the corpus was built ("job", "work" are kept on purpose — they are substantive).

# %%
tok = RegexTokenizer(inputCol="clean", outputCol="tokens_all", pattern=r"\s+", minTokenLength=2)
EXTRA_STOP = """im ive id youre theyre dont doesnt didnt cant wont isnt arent wasnt werent shouldnt wouldnt couldnt
thats theres whats lets also like just get got getting really even still much many lot lots thing things
know think want would could should one two way go going make made use used using well yeah yes ok okay
actually pretty sure right good bad see say said etc anyone someone something anything everything every
always never ever maybe probably though since back take come need feel kind sort around may might
us people time year years day days new first last next r gt amp http https www com""".split()
sw = StopWordsRemover.loadDefaultStopWords("english") + EXTRA_STOP
rm = StopWordsRemover(inputCol="tokens_all", outputCol="tokens", stopWords=sw)
df = rm.transform(tok.transform(df)).drop("tokens_all")
df = df.withColumn("n_tokens", F.size("tokens"))

# %% [markdown]
# ## 4. AI-type tagging (transparent lexicon rules)
# A post can mention more than one kind of AI, so we tag two flags and derive a 4-level category:
# `generative` only, `non-generative` only, `both`, or `unspecified` (neither flag fires).
# These rules are a first pass; `aitype_validation_sample.csv` is a stratified sample for human coding
# to estimate their precision/recall before reporting AI-type shares in the paper.

# %%
GEN = r"""\b(chatgpt|openai|gpt|llm|genai|chatbots?|claude|claude_code|anthropic|gemini|bard|copilot|cursor (ai|ide|editor)|codex|
windsurf|deepseek|perplexity|grok|llama|mistral|midjourney|dalle|stable_diffusion|adobe firefly|firefly|sora|
ai_generated|ai slop|slop|ai art|ai (assisted |powered )?(coding|code|codes|coder)|ai written|ai images?|ai image|image generat\w*|text to image|ai video|ai voice|voice clon\w*|deepfakes?|
generative|prompting|prompt engineer\w*|vibe_coding|ai agents?|agentic|coding (assistant|agent)s?|
ai (writ\w+|draft\w*|wrote|summar\w+)|ai scribes?|ambient (ai|scribe|listening)|abridge|dax|nabla|
harvey ai|cocounsel|lexis\+? ?ai|westlaw (ai|precision)|magicschool|brisk|khanmigo|notebooklm|ai assistants?)\b"""
NONGEN = r"""\b(ai|gpt|chatgpt)?\s?(detectors?|detection)\b|\b(turnitin|gptzero|zerogpt|originality ai)\b|
\b(predictive (model|analytics|ai)\w*|risk (score|prediction|model)\w*|early warning (score|system)|sepsis (alert|model)\w*|
computer vision|image recognition|facial recognition|face recognition|speech recognition|voice recognition|speech to text|
dictation|ocr|fraud detection|anomaly detection|ai (screening|screens|screened|reads|flagged|flags)|
applicant tracking|ats|resume screen\w*|recommendation (algorithm|engine|system)s?|ai radiology|radiology ai|
(ai|algorithm\w*) (read|reads|interpret\w*) (scans|images|xrays|ekgs|ecgs)|ai classif\w*|ai proctor\w*)\b"""
# patterns are written over several lines for readability; join them (literal spaces inside multiword terms are kept)
gen_re = GEN.replace("\n", "")
nongen_re = NONGEN.replace("\n", "")
df = (df.withColumn("has_gen", F.col("clean").rlike(gen_re).cast("int"))
        .withColumn("has_nongen", F.col("clean").rlike(nongen_re).cast("int"))
        .withColumn("ai_type", F.when((F.col("has_gen") == 1) & (F.col("has_nongen") == 1), "both")
                                .when(F.col("has_gen") == 1, "generative")
                                .when(F.col("has_nongen") == 1, "non-generative")
                                .otherwise("unspecified")))

# %% [markdown]
# ## 5. Filtering and outliers
# * Drop posts with < 5 content tokens (nothing for a topic model to learn from); keep them counted for RQ3 volumes.
# * Cap extremely long posts at 600 tokens for the topic model so a few essays don't dominate word counts.

# %%
# Audit flag: posts the upstream classifier kept that contain no explicit AI term at all.
AI_ANY = r"\b(ai|genai|llm|chatgpt|gpt|openai|machine_learning|deep_learning|bots?|chatbots?|copilot|claude|gemini|midjourney|neural)\b"
df = df.withColumn("no_ai_term", (~F.col("clean").rlike(AI_ANY) & (F.col("has_gen") == 0) & (F.col("has_nongen") == 0)).cast("int"))
df = df.withColumn("tokens_tm", F.slice("tokens", 1, 600)).withColumn("tm_ok", (F.col("n_tokens") >= 5).cast("int"))
df.cache()
print(df.groupBy("tm_ok").count().collect())
df.groupBy("occupation", "subreddit").count().orderBy("occupation").show()
df.groupBy("ai_type").count().orderBy(F.desc("count")).show()
print("posts with no explicit AI term (audit):", df.where("no_ai_term = 1").count())

# %%
df.write.mode("overwrite").parquet(f"{OUT}/posts_clean.parquet")

# Stratified validation sample for the AI-type rules: 30 per (ai_type) x up to 10 communities, seed fixed.
from pyspark.sql.window import Window
w = Window.partitionBy("ai_type", "subreddit").orderBy(F.rand(7))
samp = (df.withColumn("r", F.row_number().over(w)).where("r <= 8")
          .select("post_id", "subreddit", "ai_type", "title", F.substring("body", 1, 1500).alias("body_excerpt"),
                  F.lit("").alias("human_ai_type")))
samp.toPandas().to_csv(f"{OUT}/aitype_validation_sample.csv", index=False)
print("validation sample:", samp.count())
