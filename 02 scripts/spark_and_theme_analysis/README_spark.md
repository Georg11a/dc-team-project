# Spark on the full corpus

1. Copy `nb00_spark_full_corpus_benchmarks.ipynb` and `run_spark_bench.slurm` into
   `/scratch/wsn4bd/distributed_computing_labs/scripts_v1/` on Rivanna.
2. Put `relevant_posts_final_10communities.jsonl` in `data/`. Set `--account`. If you have Script 2's
   per-post RoBERTa score file, set `SCORES_FILE` (columns `id`, `score`).
3. Quick test first: `REPEATS=1 BENCH_FRAC=0.05 SLURM_CPUS_PER_TASK=4` in an interactive session.
4. `sbatch run_spark_bench.slurm`. Results: `spark_out/benchmarks/summary.json`, CSVs, and `spark_out/fig/*.png`.

Tested end to end on a 79k-post mock corpus (2 cores). Real numbers come only from the Rivanna run.
