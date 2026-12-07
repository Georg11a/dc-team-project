# Execution snapshot — December 4, 2026

Repository documentation and aggregate classifier exports were updated on December 7 to match the final paper. This table still describes the original execution snapshot. The paper focuses on relevance classification (RQ1), corpus construction, Spark benchmarks, and descriptive shares; the theme/community-classifier work below is supplementary. See [classifier artifact provenance](../01%20data/relevance_classifier/provenance.json) for verified original results imported from the Rivanna archive and the [artifact inventory](CLASSIFIER_RESULTS_DOWNLOAD.md).

Status is based on notebook output saved in the submitted ZIP. A saved successful execution is evidence about that notebook, not a guarantee that every exported file was produced in the same run.

| Component | Evidence in the ZIP | How to present it |
|---|---|---|
| nb00 | 14/14 code cells executed; no saved errors; benchmark CSVs and figures present | Completed single-node Spark preprocessing/performance experiment |
| Notebook 02, 2,650-label version | 32/32 code cells executed; no saved errors | Executed relevance-model training/evaluation notebook |
| nb01–nb05 and nb07 | All code cells show execution counts; no saved errors | Executed theme-analysis notebooks; check table/figure version consistency |
| Original nb06 | 8/8 code cells executed; no saved errors | Historical classifier result; test-informed model selection needs correction |
| Corrected nb06 CV Macro F1 | One attempted copy failed because `out/posts_clean.parquet` was sought from `scripts_v1/`; clean supplied copy has no executions | Run from the theme analysis directory or set `NB06_INPUT`; do not attribute old classifier metrics to this version |
| New DeBERTa full-corpus inference | Prepared 1,844,831 unique posts, then stopped because CUDA was unavailable | Input preparation succeeded; full inference and the resulting new corpus are not established by this snapshot |

## Which notebook is “03”?

The project has several historical notebooks beginning with `03`, including full-corpus RoBERTa inference and sample EDA variants. Their numbers alone do not identify the workflow.

The separately shared `03_Full_Corpus_Scoring_Spark.ipynb` is a proposed Spark/Pandas-UDF RoBERTa scoring and aggregation workflow. That attachment still had a placeholder raw-data path and a 20,000-row trial configuration. It was not included in this submitted ZIP and is not used here as evidence of a completed full-corpus run.

nb00 is different: it benchmarks Spark preprocessing and reads an already selected relevant-post file; it does not call the transformer model to generate those relevance decisions.

## Classifier results are versioned by method

The current `community_classifier` figures and `clf_*` tables were exported from original nb06. Its `clf_cv_results.csv` contains `cv_weighted_f1`; the winner is selected using test Macro F1. Use these only with that methodological description.

The corrected notebook independently fits vocabulary, IDF, domain masking, LDA, scaling, feature selection, and class weights inside each training fold; selects the model/configuration by three-fold Macro F1; freezes the choice; then evaluates the selected model on test. New results must come from its own timestamped `out/nb06_cv_macro/` directory.

## DeBERTa is an additional analysis

The requested DeBERTa rerun was motivated after viewing the model test comparison. Its decision threshold is still read from its original validation result (approximately 0.55); it is not retuned on test labels. Do not describe the model switch as a new independent blind validation or as the original validation-selected champion.

The new inference file would contain model-selected posts only, without automatically adding the original manual/LLM override records. Differences from the previous 26,343-post corpus therefore need to distinguish the model change from the override policy change.
