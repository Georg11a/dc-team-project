# Relevance-classifier results for the final paper

These are the **binary AI-and-work relevance** results, not the ten-class community classifier. Training used 2,553 usable posts from the 2,650-post reviewed LLM-label pool. The held-out test set has 513 posts (168 relevant); the champion is RoBERTa with threshold 0.70.

| File | Source and status |
|---|---|
| `evaluation.json` | Exact JSON object recovered from the executed 2,650-label Notebook 02 output; all six models and split counts. |
| `champion.json` | Reconstructed from the notebook's recorded champion, threshold, run path, and artifact-writing code. Not a downloaded original; `model_path` is a historical Rivanna path. |
| `champion_subgroups.json` | Copied unchanged from an existing local download. Every subgroup partition reproduces the evaluation's sample size, positive count, and confusion matrix; confirm original run provenance when downloading server artifacts. |
| `test_metrics.csv` | Numeric fields exported from `evaluation.json` without rounding. |
| `provenance.json` | Source notebook SHA256, extraction location, checks, and outstanding original files. |

The paper's rounded Table 3 agrees with this evaluation. Scores measure agreement with reviewed LLM labels. The 350 human-labeled posts were held out of training, validation, and test.

Download the original `evaluation.json`, `champion.json`, `validation.json`, `cv_results.json`, `run_config.json`, and `champion_subgroups.json` from the **same run**, following the [checklist](../../docs/CLASSIFIER_RESULTS_DOWNLOAD.md). Original files should replace recovered/reconstructed versions only after consistency checks and an update to provenance. No missing validation or CV scores have been invented.
