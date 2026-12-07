# Original relevance-classifier figures

These 13 PNG/PDF files were copied unchanged from the final 2,650-label training run's Rivanna export. They describe binary relevance classification, separate from the ten-class community-classifier figures elsewhere in this repository.

- `*_confusion.png`: test confusion matrices for the six models.
- `eda_label.png`, `eda_subreddit.png`: distributions in the usable labeled sample.
- `hyperparameter_sensitivity.png`: training CV F1 by configuration index.
- `visualizations/model_f1_comparison.{png,pdf}`: test F1 comparison; RoBERTa remains the validation-selected champion.
- `visualizations/model_metrics_heatmap.{png,pdf}`: test accuracy, precision, recall, F1, and AUROC.

The test set has 513 posts, including 168 relevant posts. Scores measure agreement with reviewed LLM labels. Two duplicate `.ipynb_checkpoints` images from the export were excluded.

See [numeric results](../../01%20data/relevance_classifier/) and [original file hashes](../../01%20data/relevance_classifier/provenance.json).
