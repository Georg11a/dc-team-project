#!/usr/bin/env bash
# Archive only the explicitly listed older project notebooks.
# Usage: bash archive_old_notebooks.sh [project_directory]
set -euo pipefail

project="${1:-/sfs/weka/scratch/wsn4bd/distributed_computing_labs/scripts_v1}"
cd -- "$project"

keep03='03_Full_Corpus_Inference_and_Trends.ipynb'
keep04='04_Analyze_3000_Posts_with_Semantics.ipynb'
keep_early='04_Inspect_Early_Relevant_Posts_fixed.ipynb'
keep02='02_Model_Training_and_Evaluation_3000_English.ipynb'
if [[ ! -f "$keep02" ]]; then
  keep02='02_Model_Training_and_Evaluation_combined_v2_English_fixed.ipynb'
fi

# Refuse to archive anything if a replacement shown in the review is missing.
for name in "$keep02" "$keep03" "$keep04" "$keep_early"; do
  if [[ ! -f "$name" || -L "$name" ]]; then
    printf 'STOP: expected a regular retained notebook: %s\n' "$name" >&2
    exit 1
  fi
done

older=(
  '02_Model_Training_and_Evaluation.ipynb'
  '02_Model_Training_and_Evaluation_combined_v2_English.ipynb'
  '02_Model_Training_and_Evaluation_combined_v2_English_fixed.ipynb'
  '04_Analyze_3000_Posts_10_Subreddits.ipynb'
  '04_Analyze_3000_Posts_10_Subreddits_fixed.ipynb'
  '04_Inspect_Early_Relevant_Posts.ipynb'
  '11_Relevant_Post_Workflow_Analysis.ipynb'
  '12_Semantic_Workflow_and_Trends.ipynb'
)

archive=$(mktemp -d "$PWD/_notebook_archive_20261115_XXXXXX")
printf 'original_path\tarchived_path\n' > "$archive/manifest.tsv"
count=0
for name in "${older[@]}"; do
  [[ "$name" == "$keep02" ]] && continue
  if [[ -f "$name" && ! -L "$name" ]]; then
    mv -- "$name" "$archive/$name"
    printf '%s\t%s\n' "$PWD/$name" "$archive/$name" >> "$archive/manifest.tsv"
    count=$((count + 1))
    printf 'Archived: %s\n' "$name"
  fi
done

printf '\nArchived %s notebooks to:\n%s\n\nRetained notebooks:\n' "$count" "$archive"
find . -maxdepth 1 -type f -name '*.ipynb' -print | sort
printf '\nData, model weights, results, and running kernels were not modified.\n'
