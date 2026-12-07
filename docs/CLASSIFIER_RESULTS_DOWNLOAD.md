# Classifier result archive: imported originals and export guide

**Status: complete.** The user-supplied `classifier_results_final2650.tar.gz` has been checked and imported: 10 original JSON files and 13 original figures. The prior recovered/reconstructed JSON files were replaced with the archive originals; their parsed contents match. Two duplicate Jupyter checkpoint images were excluded. Archive and file SHA256 hashes are recorded in [provenance](../01%20data/relevance_classifier/provenance.json).

Use the run recorded in the executed **2,650-label Notebook 02**:

```text
/sfs/weka/scratch/wsn4bd/distributed_computing_labs/scripts_v1/runs/
final_labels_2650_cdfad2dd230b4fbd94cfc19c53bea94e/
```

The two lines above form one path. This run has 2,553 usable labels, splits of 1,531/509/513, and validation-selected RoBERTa at threshold 0.70. Do not use the older 289-test-post evaluation or the `nb06` community-classifier output.

## Imported original files

| File inside the run | Why download it | Current repository status |
|---|---|---|
| `evaluation.json` | Six-model test metrics, confusion matrices, split counts | Original imported; matches saved notebook evaluation |
| `champion.json` | Frozen champion, threshold, backend, model location | Original imported; matches prior reconstruction |
| `validation.json` | Validation metrics and threshold-selection evidence | Original imported |
| `cv_results.json` | Hyperparameter configurations and per-fold scores | Original imported |
| `run_config.json` | Run settings and reproducibility metadata | Original imported |
| `champion_subgroups.json` | Champion metrics by community, year, and label source | Original imported; matches previous download and overall test metrics |

These additional original metadata files were also imported:

```text
models/bert/training_metadata.json
models/roberta/training_metadata.json
models/deberta/training_metadata.json
embedding_config.json
```

The JSON results are in `01 data/relevance_classifier/`. Transformer metadata is stored under `training_metadata/{bert,roberta,deberta}/training_metadata.json` there, preserving the original bytes from the archive's `models/` paths. Figures are in `04 visualizations/relevance_classifier/`, retaining the archive's `visualizations/` subfolder for comparison plots.

The transformer metadata records checkpoints, token limits, optimizer settings, truncation counts, and training losses. Model weights are not required to publish result tables. They are needed separately if you want to rerun inference.

## Export again if needed

The current export is already complete. For a future export, run this in a Rivanna terminal. It checks the six required files and creates a fresh temporary export directory without changing the training run:

```bash
python3 - <<'PY'
from pathlib import Path
import tarfile
import tempfile

run = Path('/sfs/weka/scratch/wsn4bd/distributed_computing_labs/scripts_v1/runs/final_labels_2650_cdfad2dd230b4fbd94cfc19c53bea94e')
required = ['evaluation.json', 'champion.json', 'validation.json',
            'cv_results.json', 'run_config.json', 'champion_subgroups.json']
optional = ['embedding_config.json'] + [
    f'models/{name}/training_metadata.json'
    for name in ('bert', 'roberta', 'deberta')
]
missing = [name for name in required if not (run / name).is_file()]
if missing:
    raise SystemExit(f'Missing required files: {missing}')
export_dir = Path(tempfile.mkdtemp(prefix='classifier_results_export_', dir=Path.home()))
archive = export_dir / 'classifier_results_final2650.tar.gz'
files = {run / name for name in required + optional if (run / name).is_file()}
for pattern in ('*.png', '*.pdf', '*.svg'):
    files.update(run.glob(pattern))
    if (run / 'visualizations').is_dir():
        files.update(p for p in (run / 'visualizations').rglob(pattern)
                     if '.ipynb_checkpoints' not in p.parts)
with tarfile.open(archive, 'w:gz') as bundle:
    for path in sorted(files):
        bundle.add(path, arcname=str(path.relative_to(run)), recursive=False)
print('Download this file:', archive)
PY
```

Download the printed `.tar.gz` through the Rivanna file browser or your usual transfer client. Do not upload the whole `runs/` folder: it can contain post-level inputs, prediction records, and large checkpoints. The packaging command includes the listed aggregate/configuration artifacts and result figures, excluding notebook checkpoints.

## Verification checks

- `evaluation.json`: every model has `n = 513` and `positives = 168`; champion is `roberta`.
- `champion.json`: model `roberta`, threshold `0.70`, selection by validation positive-class F1.
- RoBERTa: F1 `0.8059701492537313`, AUROC `0.9360248447204969`, confusion matrix `[[313, 32], [33, 135]]`.
- `validation.json` and `cv_results.json`: same run/configuration as the evaluation; do not substitute a later experiment.
- Review configuration/metadata for credentials or private information before publication. Keep post IDs, text, split manifests, and per-post predictions out of this aggregate result bundle.

These checks passed for the imported bundle, including validation-based champion selection, threshold selection, three-fold CV consistency, and training metadata. Any future replacement should repeat them and update `provenance.json` with source hashes. Keep downloaded archives outside Git. Private reproduction may additionally require `split_manifest.jsonl`, model weights/tokenizers, and post-level predictions; those are not part of this public result request.
