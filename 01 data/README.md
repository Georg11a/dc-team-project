# Aggregate data and classifier results

This directory publishes aggregate statistics and derived classifier results supporting the final paper. Reddit post text is not distributed in the current repository tree.

- `monthly_counts.csv`: full-corpus monthly counts exported by nb00, used as prevalence denominators (810 community-month rows).
- `volume_by_community_year.csv`: selected-corpus volume summary from theme analysis. The existing export has 10 rows; inspect its columns before treating it as a complete community-by-year panel.
- `relevance_classifier/`: the final paper's 513-post test evaluation, champion information, subgroup metrics, and artifact provenance.
- `manifest.json`: byte sizes, row counts, and SHA256 hashes for the two aggregate CSVs above.

`relevant_posts_final_10communities.jsonl` (26,343 posts) is a local research input, excluded from Git along with other JSONL corpora. To rerun the theme notebooks, obtain the authorized research input separately and place/link it under `ai_work_theme_analysis/data/` on Rivanna. The full raw corpus is also required for nb00 and full-corpus inference.

See [reproduction instructions](../docs/REPRODUCING.md), [classifier artifact provenance](relevance_classifier/provenance.json), and the [original artifact inventory and export guide](../docs/CLASSIFIER_RESULTS_DOWNLOAD.md).
