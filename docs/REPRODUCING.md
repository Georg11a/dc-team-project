# Running the archived project on Rivanna

The repository organizes a submission snapshot. Most source notebooks retain the team's original Rivanna paths; cloning the repository is not sufficient to run them without data and the appropriate environment.

Raw and selected post-level JSONL are not distributed in the current repository tree. Obtain the authorized research inputs separately. Final-paper classifier aggregates are in `01 data/relevance_classifier/`; original validation/CV artifacts and configuration are now included. See [the artifact inventory and export guide](CLASSIFIER_RESULTS_DOWNLOAD.md) for their locations and instructions for future exports.

## Original server layout

```text
/scratch/wsn4bd/distributed_computing_labs/scripts_v1/
├── data/
│   ├── raw/*.jsonl
│   └── relevant_posts_final_10communities.jsonl
├── nb00_spark_full_corpus_benchmarks.ipynb
├── run_spark_bench.slurm
├── spark_out/
├── ai_work_theme_analysis/
│   ├── nb01_...ipynb … nb07_...ipynb
│   ├── theme_match.py
│   ├── theme_reference.json
│   ├── data/relevant_posts_final_10communities.jsonl
│   ├── out/
│   └── fig/
└── runs/<training-run>/models/<model>/
```

The ten-community raw data previously checked on Rivanna consisted of 810 JSONL files (81 per community). `.coverage.json` files are collection records, not posts. The archive held copies of files already extracted there; the DeBERTa ingestion script deduplicates archive/plain records by Reddit post ID.

## Environment

The executed nb00 used **PySpark 3.5.7 and Java 17**. The original theme `requirements.txt` still pins 3.5.3; treat it as historical and use the supplied `requirements-rivanna.txt` for the corrected Spark workflow. Existing successful environments are preferable to silently upgrading packages.

Use the team's PyTorch 2.9.0 Jupyter kernel where applicable. `jdk4py` can supply `JAVA_HOME` for Spark. A PyTorch kernel alone does not allocate a GPU: transformer inference needs a GPU session and `torch.cuda.is_available()` must be true. Do not launch long jobs on a login node.

## nb00: data preparation and benchmarks

Copy nb00 and its Slurm script from `02 scripts/spark_and_theme_analysis/` to the server's `scripts_v1/`. Verify the allocation and resource request in the Slurm file. The notebook supports `PROJECT_DIR`, `RAW_GLOB`, `FINAL_RELEVANT`, `OUT_DIR`, `DRIVER_MEM`, `BENCH_FRAC`, and `REPEATS` environment variables.

nb00 writes Parquet/intermediate features and writes CSV/JSON summaries to `spark_out/benchmarks/`. It does not train or execute the transformer relevance filter. Running it again overwrites several existing output paths; choose a new `OUT_DIR` to preserve an earlier run.

## Theme analysis

Copy the contents of `02 scripts/spark_and_theme_analysis/theme/` into the server's `ai_work_theme_analysis/`. Place/link the chosen relevant JSONL in its `data/` folder. Execute nb01, nb02, nb03, nb04, nb05 and nb07 in order, with the model/classifier step as described below.

The archived `run_all_notebooks.sh` is a historical helper: it regenerates notebooks from `.py`, runs original nb06, omits nb07, and does not provide reliable failure handling. For this submission, run the notebooks explicitly rather than relying on that helper.

Keep `theme_match.py` and `theme_reference.json` beside nb04/nb05. If theme matching requires manual names on a new corpus, review the topic match rather than bypassing the check. Do not reuse intermediate Parquet/model directories across different relevant corpora.

## Corrected nb06

Copy `nb06_community_classifier_cv_macro.ipynb` from `02 scripts/deberta_and_nb06/` into the analysis folder and execute it there after nb01. It reads `out/posts_clean.parquet`. Alternatively set the absolute `NB06_INPUT` environment variable before executing its configuration cell.

The earlier failure occurred because it was launched from `scripts_v1/`, causing it to look for `scripts_v1/out/posts_clean.parquet` instead of `scripts_v1/ai_work_theme_analysis/out/posts_clean.parquet`.

Use a fresh notebook kernel. New classifier output is stored under `out/nb06_cv_macro/<timestamp_suffix>/`. Verify `completion.json` before treating the run as successful. The supplied old `clf_*` tables are not the results of this corrected notebook.

## DeBERTa full-corpus alternative

Use the files in `02 scripts/deberta_and_nb06/` together, following `RUN_ON_RIVANNA.txt`. The script loads a **fine-tuned local checkpoint**, its tokenizer and `training_metadata.json`, with the threshold from that training run's `validation.json`. Those trained model files are not in Git.

`--prepare-only` scans all inputs and stores unique posts. The CUDA stage scores pending posts and supports restart through `progress.sqlite`. A completed output must have `summary.json` with `status=COMPLETED`. The saved notebook in this snapshot stopped at the CUDA check.

If adopting the new relevant corpus, regenerate all downstream analysis into a separate output directory. Do not silently replace the old 26,343-post corpus while retaining its old figures or narrative counts.

## Regenerate the performance overview figure

From the repository root, with NumPy and Matplotlib installed:

```bash
python "02 scripts/spark_and_theme_analysis/make_performance_figure.py"
```

This uses the exported benchmark CSVs and produces PNG/PDF under `04 visualizations/spark_benchmarks/`. It does not rerun Spark or alter measured values.
