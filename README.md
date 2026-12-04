# DS 7200 · AI and work across Reddit communities

Course code, exported figures, and result tables from the team's Rivanna workflow. The repository was organized from `course_submission_20261204.zip` on December 4, 2026. It preserves the folder names used in the team's shared drive.

**Start with the executed nb00 for Spark performance, the 2,650-label Notebook 02 for relevance-model training, and nb01–nb07 for the downstream analysis.** DeBERTa full-corpus inference and the corrected CV Macro F1 community classifier are additional work in progress, not completed results in this snapshot.

## Where to start

| Material | Location |
|---|---|
| Full-corpus Spark preprocessing and benchmarks | [nb00](02%20scripts/spark_and_theme_analysis/nb00_spark_full_corpus_benchmarks.ipynb) |
| Collection and annotation | [Notebook 01](02%20scripts/additional_scripts/01_Data_Collection_and_LLM_Annotation.ipynb) |
| Relevance-model training and evaluation | [Notebook 02, 2,650-label version](02%20scripts/additional_scripts/02_Model_Training_and_Evaluation_2650_English.ipynb) |
| Text preprocessing, LDA, distinctive words, semantic comparison, and story figures | [Theme notebooks](02%20scripts/spark_and_theme_analysis/theme/) |
| DeBERTa full-corpus experiment and revised nb06 | [Experimental notebooks](02%20scripts/deberta_and_nb06/) |
| Figures | [04 visualizations](04%20visualizations/) |
| Numeric results behind the figures | [Results tables](04%20visualizations/results_tables/) |
| What ran, and what is still pending | [Run status](docs/RUN_STATUS.md) |
| Data placement and rerunning | [Reproduction guide](docs/REPRODUCING.md) |

## What the pipeline does

1. **Notebook 01** collects Reddit posts and prepares annotation samples.
2. **Notebook 02** trains relevance classifiers. The existing workflow selected RoBERTa using validation data, then evaluated it on test data. These relevance metrics are measured against the experiment's labels; they are not automatically human-validated accuracy.
3. **Full-corpus inference** uses a trained relevance classifier to select posts for analysis. Several earlier RoBERTa inference scripts are retained in `additional_scripts`; the new DeBERTa alternative is separate.
4. **nb00** reads and cleans the full corpus with Spark, writes partitioned Parquet, audits an existing relevant-post file, and benchmarks storage/query workflows, caching, partitions, and CPU parallelism. It does **not** run RoBERTa/DeBERTa itself.
5. **nb01–nb05 and nb07** analyze the selected posts using PySpark together with Python statistics and plotting tools.
6. **nb06** predicts a post's community using Spark ML. This ten-class task is different from Notebook 02's binary relevance task.

## Spark performance snapshot

The exported nb00 result contains **1,844,831 raw rows**, **1,844,830 cleaned rows**, and **26,343 relevant posts** in the supplied analysis file.

![Spark preprocessing benchmarks](04%20visualizations/spark_benchmarks/spark_performance_overview.png)

- Monthly counts: **5.66 s** for raw JSONL plus cleaning versus **0.25 s** for prepared, partitioned Parquet.
- Full-corpus read, clean, and aggregate: **55.3 s** with one core versus **5.5 s** with 16 cores under the tested configurations.
- Cached logistic-regression timing benchmark: **16 partitions** was fastest among the tested values.

Both storage workflows use Spark. These are **single-node configuration benchmarks**, not a Spark-versus-Python comparison or a multi-node scaling experiment. The Parquet query timing excludes earlier preparation; changing cores also changes the configured shuffle partitions. The one-core measurement is a single run; the other reported timings generally use the median of three runs. The LR fit experiment measures runtime, not the quality of the final relevance model.

See the [benchmark CSVs and summary](04%20visualizations/results_tables/spark_benchmarks/).

## Reading the analysis results

The saved community-classifier figures and `clf_*.csv` tables belong to the **original nb06**. That implementation tunes with weighted F1 and selects a winner using test Macro F1. They must not be presented as outputs of the corrected CV Macro F1 notebook. The corrected notebook selects both model family and hyperparameters using development-only CV Macro F1 and reserves test data for the frozen winner; a successful real-data rerun is not included yet.

The original theme README is retained as historical context. Some narrative topic labels and numbers predate the later nb04/nb05/nb07 update. Check current exported tables and the corresponding notebook before quoting a result; the import does not establish that every old plot was regenerated together.

## Data and provenance

The [01 data](01%20data/) folder contains the existing 26,343-post relevant corpus and two aggregate count tables, added separately from the submission ZIP. Complete raw Reddit JSONL and its archives, trained model weights, caches, intermediate Parquet/NumPy data, and SQLite checkpoints are not included. The `03 presentation + papers` shared-drive folder is not included. See the data README for placement and reproduction limits.

Historical and experimental notebook outputs were cleared to keep the repository small. Executed nb00, theme notebooks, and the current 2,650-label training notebook retain their outputs. Original execution counts/errors are recorded in [notebook_execution_status.json](docs/notebook_execution_status.json); file mappings and source hashes are in [import_manifest.json](docs/import_manifest.json). The original ZIP is unchanged.

This repository collects team materials and earlier variants; inclusion does not assert individual authorship or successful execution. No blanket license has been assigned to contributed code or source Reddit content.
