# Relevance-classifier results for the final paper

These are the **binary AI-and-work relevance** results, not the ten-class community classifier. Training used 2,553 usable posts from the 2,650-post reviewed LLM-label pool. The held-out test set has 513 posts (168 relevant); the champion is RoBERTa with threshold 0.70.

The JSON files are **original Rivanna artifacts**, copied byte-for-byte from `classifier_results_final2650.tar.gz`. The original evaluation, champion, and subgroup JSON contents match the earlier recovered/reconstructed versions; those versions have now been replaced by the original bytes.

| File | Contents |
|---|---|
| `evaluation.json` | All six models' test metrics, confusion matrices, and split counts. |
| `champion.json` | Frozen champion, threshold, backend, and historical Rivanna model path. |
| `validation.json` | Validation metrics, selected hyperparameters, and threshold sensitivity. |
| `cv_results.json` | Hyperparameter configurations, three-fold training CV metrics, and mean F1. |
| `run_config.json` | Original run settings and server input/output paths. |
| `champion_subgroups.json` | Champion metrics by community, year, and label source. |
| `embedding_config.json` | MiniLM encoder, sequence length, normalization, and truncation settings. |
| `training_metadata/{bert,roberta,deberta}/training_metadata.json` | Original transformer metadata from the archive's `models/` directory; weights are not included. |
| `test_metrics.csv` | Derived numeric fields exported from the original `evaluation.json` without rounding. |
| `provenance.json` | Archive hash, member-to-repository mapping, per-file hashes, and verification checks. |

The paper's rounded Table 3 agrees with this evaluation. RoBERTa's validation F1 is **0.817891**, the highest among the six models; its test F1 is **0.805970**. Selected thresholds match the validation artifacts, selected hyperparameters maximize mean training CV F1, and subgroup counts/confusion matrices reproduce the overall test evaluation. Scores measure agreement with reviewed LLM labels. The 350 human-labeled posts were held out of training, validation, and test.

[Original result figures](../../04%20visualizations/relevance_classifier/) include confusion matrices, sample distributions, hyperparameter sensitivity, and model comparisons. Two byte-identical Jupyter checkpoint images were excluded. All 23 imported original files retain their archive bytes; only the CSV and provenance file are generated locally.

The [artifact inventory and export guide](../../docs/CLASSIFIER_RESULTS_DOWNLOAD.md) records the completed download. No aggregate classifier artifacts remain outstanding for this bundle. Original server paths are retained as provenance, not portable local paths; model weights and private post-level inputs are still required separately for rerunning training or inference.
