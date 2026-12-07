# AI and Work Discourse in Occupational Reddit Communities

DS 7200 team project by **Georgia Bai, Siwan Kim, and Sean Zhang**, University of Virginia. This repository contains code, aggregate statistics, and derived result tables supporting the final paper, *AI and Work Discourse in Occupational Reddit Communities*.

The paper focuses on **RQ1: how to identify AI-and-work discussions across a large Reddit corpus**. It compares six relevance classifiers, constructs a 26,343-post analysis corpus, and uses Spark to measure community and temporal shares and processing performance. Cross-occupation concerns (RQ2) and changes in discourse composition (RQ3) are subsequent research directions; the exploratory theme notebooks are supplementary work.

## Main findings

- **1,844,831 collected posts** from ten occupational subreddits, January 2020–September 2026; **1,844,830** remain after cleaning.
- **RoBERTa**, selected using validation positive-class F1 with threshold **0.70**, achieves **0.806 F1** and **0.936 AUROC** on the 513-post held-out test set.
- The final corpus contains **26,343 relevant posts (1.43%)**, combining model screening with reviewed labels.
- On one Rivanna node, prepared partitioned Parquet makes monthly aggregation **22.9× faster**; a full read–clean–aggregate pass falls from **55.3 s on one core to 5.5 s on 16 cores**.

Classifier scores measure agreement with reviewed LLM annotations, not independently established human-label accuracy. Raw and selected Reddit post files are excluded from the current repository tree; aggregate results are provided below.

## Repository guide

| Material | Location |
|---|---|
| Collection, sampling, and annotation | [Notebook 01](02%20scripts/additional_scripts/01_Data_Collection_and_LLM_Annotation.ipynb) |
| Six relevance classifiers and evaluation | [Notebook 02: 2,650-label version](02%20scripts/additional_scripts/02_Model_Training_and_Evaluation_2650_English.ipynb) |
| Full-corpus GPU scoring scripts and historical variants | [Additional scripts](02%20scripts/additional_scripts/) |
| Full-corpus Spark cleaning, aggregation, and benchmarks | [nb00](02%20scripts/spark_and_theme_analysis/nb00_spark_full_corpus_benchmarks.ipynb) |
| Relevance-classifier metrics and provenance | [01 data/relevance_classifier](01%20data/relevance_classifier/) |
| Aggregate counts and data availability | [01 data](01%20data/) |
| Benchmark and supplementary analysis tables | [Results tables](04%20visualizations/results_tables/) |
| Exported figures | [04 visualizations](04%20visualizations/) |
| Environment and reproduction steps | [Reproduction guide](docs/REPRODUCING.md) |
| Executed versus pending work | [Run status](docs/RUN_STATUS.md) |
| Original artifact inventory and export instructions | [Result archive guide](docs/CLASSIFIER_RESULTS_DOWNLOAD.md) |

## Data and annotation

All posts were collected through the Arctic Shift API without keyword filtering; comments were not collected. The observation window is **January 1, 2020–September 30, 2026 (UTC)**. Monthly JSONL collection files include coverage records, and missing archive periods must not be interpreted as zero activity.

A post is relevant when it connects **generative AI to work**, including employment, tasks, professional learning, competence, collaboration, or responsibility. Generative AI without a work connection, non-generative automation, and unrelated meanings of “AI” are excluded.

The development sample contains **3,000 posts**, 300 per subreddit, sampled within keyword-matching and nonmatching strata. Keywords are retrieval categories, not relevance labels. Of these posts:

- **350 received human labels**: 50 jointly calibrated posts and 150 additional posts per annotator. Initial agreement on the 50 shared posts was 72% (Cohen's κ = 0.44, including `unclear`); all 14 disagreements informed refined labeling rules.
- **2,650 received independent labels from two LLMs**; 453 disagreements were adjudicated. Excluding 97 unclear cases leaves **2,553 usable posts**: 775 relevant and 1,778 not relevant.
- Grouped splits contain **1,531 training**, **509 validation**, and **513 test** posts. Exact duplicates, crossposts, and near duplicates are grouped to prevent leakage. The 350 human-labeled posts are held out from these splits.

## Relevance classification: RQ1

Three Spark MLlib pipelines are compared with three fine-tuned transformers. Hyperparameters use grouped three-fold CV within the training split; thresholds and the champion use validation data. The champion is frozen before test evaluation. Transformers are fine-tuned for three epochs with a maximum sequence length of 256 tokens.

The following reproduces paper Table 3, rounded to three decimals. Precision, recall, and F1 refer to the relevant class; the test set contains **513 posts, including 168 relevant posts**.

| Model | Accuracy | Precision | Recall | F1 | AUROC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | .784 | .654 | .720 | .686 | .838 |
| TF-IDF + random forest | .825 | .699 | .815 | .753 | .907 |
| MiniLM + gradient-boosted trees | .813 | .754 | .637 | .690 | .858 |
| BERT | .852 | .803 | .726 | .763 | .925 |
| **RoBERTa — validation-selected champion** | **.873** | **.808** | **.804** | **.806** | **.936** |
| DeBERTa-v3 | .889 | .800 | .881 | .839 | .937 |

Although DeBERTa-v3 has the highest test F1, **RoBERTa remains the validation-selected champion**. Its test confusion matrix is `[[313, 32], [33, 135]]` (rows = true labels, columns = predictions; labels = `[0, 1]`). Switching the champion after inspecting test scores would change the selection protocol.

Machine-readable results are in [evaluation.json](01%20data/relevance_classifier/evaluation.json), [champion.json](01%20data/relevance_classifier/champion.json), [champion_subgroups.json](01%20data/relevance_classifier/champion_subgroups.json), and [test_metrics.csv](01%20data/relevance_classifier/test_metrics.csv). The JSON artifacts are original files from the Rivanna export, replacing the earlier recovered/reconstructed copies without changing their metric values. Original [validation results](01%20data/relevance_classifier/validation.json), [CV results](01%20data/relevance_classifier/cv_results.json), run configuration, and transformer training metadata are also included. RoBERTa has the highest validation F1 (0.817891), confirming the recorded selection. See the [original figures](04%20visualizations/relevance_classifier/), [file hashes and verification](01%20data/relevance_classifier/provenance.json), and [artifact inventory](docs/CLASSIFIER_RESULTS_DOWNLOAD.md).

## Full-corpus screening and descriptive trends

RoBERTa scoring ran as batched GPU inference **outside Spark**. The final relevant corpus combines **25,219 model-selected posts** at threshold 0.70 and **1,124 additional posts selected through reviewed labels** (875 from the labeled sample and 249 from later review rounds). Spark confirms that all 26,343 selected IDs occur in the cleaned corpus, then computes community and monthly counts.

| Occupation | Subreddit | Cleaned posts | Relevant posts | Relevant share |
|---|---|---:|---:|---:|
| Software | r/cscareerquestions | 345,966 | 5,944 | 1.7% |
| Software | r/ExperiencedDevs | 46,207 | 3,190 | 6.9% |
| Accounting | r/Accounting | 341,034 | 4,063 | 1.2% |
| Design | r/graphic_design | 192,563 | 3,492 | 1.8% |
| Design | r/UXDesign | 56,309 | 2,778 | 4.9% |
| Law | r/Lawyertalk | 62,215 | 1,364 | 2.2% |
| Law | r/LawFirm | 22,620 | 724 | 3.2% |
| Teaching | r/Teachers | 358,782 | 3,714 | 1.0% |
| Medicine | r/nursing | 320,169 | 654 | 0.2% |
| Medicine | r/medicine | 98,965 | 420 | 0.4% |
| **Total** | | **1,844,830** | **26,343** | **1.43%** |

The overall relevant share rises from **0.86% in 2023** to **1.34% in 2024**, **3.09% in 2025**, and **5.29% in January–September 2026**. The 2026 observation window is partial. These are descriptive patterns, not evidence that specific AI releases caused the changes.

## Spark processing and performance

The full corpus comprises 810 monthly JSONL files (6.22 GB). Spark reads an explicit schema, cleans and deduplicates posts, and writes Parquet partitioned by subreddit and year (1.20 GB, approximately 5.2× smaller).

![Spark preprocessing benchmarks](04%20visualizations/spark_benchmarks/spark_performance_overview.png)

| Benchmark | Settings | Time |
|---|---|---|
| Monthly aggregation | Raw JSONL plus cleaning / prepared Parquet | 5.66 s / 0.25 s |
| Full read–clean–aggregate pass | 1 / 2 / 4 / 8 / 16 cores | 55.3 / 29.0 / 15.3 / 8.7 / 5.5 s |
| Cached logistic-regression fit | 1 / 4 / 16 / 64 / 256 partitions | 25.4 / 8.3 / 5.7 / 7.1 / 13.3 s |
| Logistic-regression fit | No cache / cache | 9.64 s / 5.71 s |

These are **single-node Spark local-mode benchmarks**. Both file-format workflows use Spark; the Parquet query excludes preparation time. Core configurations also change shuffle partitions. Timings are medians of three runs except the one-core measurement, which was timed once. The LR experiment measures fit runtime and is separate from final relevance-model quality. See the [benchmark CSVs](04%20visualizations/results_tables/spark_benchmarks/).

## Supplementary analysis and limitations

[nb01–nb07](02%20scripts/spark_and_theme_analysis/theme/) contain exploratory topic modeling, distinctive vocabulary, semantic comparisons, and a ten-class **community classifier**. That classifier is distinct from the binary relevance task in paper Table 3. Its original exported `clf_*` results used test-informed model selection; they must not be attributed to the [corrected CV Macro F1 notebook](02%20scripts/deberta_and_nb06/). The corrected run and alternative DeBERTa full-corpus inference are not established as completed by the archived submission. See [run status](docs/RUN_STATUS.md).

The paper's limitations include reviewed LLM labels, keyword-stratified sampling that differs from deployment prevalence, archive gaps, uneven community coverage, and Reddit's nonrepresentative population. Next steps are evaluation on the 350 held-out human-labeled posts, a random audit of predicted-relevant posts, and cross-occupation and temporal analysis for RQ2/RQ3.

## Reproduction and availability

Start with [requirements-rivanna.txt](requirements-rivanna.txt) and the [Rivanna reproduction guide](docs/REPRODUCING.md). Notebooks retain original server paths and require separately obtained research inputs; cloning this repository alone does not reproduce collection or full-corpus inference.

The public release contains code, aggregate statistics, and derived tables. **Raw Reddit posts and the selected post-text JSONL are not included in the current tree.** Model weights, caches, intermediate Parquet/NumPy data, and SQLite checkpoints are also excluded. The paper and presentation source files are not bundled here.

Materials were originally imported from the December 4, 2026 submission ZIP. [Import provenance](docs/import_manifest.json) and [notebook execution records](docs/notebook_execution_status.json) describe that historical snapshot; later result additions have their own provenance. No blanket license has been assigned to contributed code or source Reddit content.
