# Analysis data

These files are the existing analysis corpus and aggregate counts, not the pending DeBERTa rerun.

- `relevant_posts_final_10communities.jsonl`: 26,343 selected posts, used by the theme notebooks. Copy/link into `ai_work_theme_analysis/data/` on Rivanna. Contains post text and metadata; the existing selection combines model screening and reviewed records.
- `monthly_counts.csv`: full-corpus monthly counts exported by nb00, used as denominators for prevalence analysis.
- `volume_by_community_year.csv`: selected-corpus community/year volume table from theme analysis.

The complete raw JSONL corpus and its two archives are intentionally excluded. Consequently, this repository provides the downstream analysis input but does not contain all raw input required to rerun nb00 or full-corpus model inference.

See `manifest.json` for byte sizes, row counts, and SHA256 hashes.
