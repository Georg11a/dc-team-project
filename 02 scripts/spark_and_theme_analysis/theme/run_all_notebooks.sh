#!/bin/bash
# Convert the percent-format scripts to .ipynb and execute them in order (outputs saved in the notebooks).
cd "$(dirname "$0")"
for f in nb01_preprocess_aitype nb02_topic_model_lda nb03_distinctive_words nb04_theme_model_masked nb05_shared_vs_specific_semantics nb06_community_classifier; do
  jupytext --to ipynb -q "$f.py" -o "$f.ipynb"
  echo "== executing $f $(date +%T)"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$f.ipynb" 2>&1 | grep -v -E "WARN|JAVA|Picked" | tail -2
done
echo ALLDONE $(date +%T)
