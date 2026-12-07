# Classifier result files to download from Rivanna

Use the run recorded in the executed **2,650-label Notebook 02**:

```text
/sfs/weka/scratch/wsn4bd/distributed_computing_labs/scripts_v1/runs/
final_labels_2650_cdfad2dd230b4fbd94cfc19c53bea94e/
```

The two lines above form one path. This run has 2,553 usable labels, splits of 1,531/509/513, and validation-selected RoBERTa at threshold 0.70. Do not use the older 289-test-post evaluation or the `nb06` community-classifier output.

## Required original files

| File inside the run | Why download it | Current repository status |
|---|---|---|
| `evaluation.json` | Six-model test metrics, confusion matrices, split counts | Recovered from saved notebook output; original still useful for verification |
| `champion.json` | Frozen champion, threshold, backend, model location | Reconstructed from notebook evidence; original still needed |
| `validation.json` | Validation metrics and threshold-selection evidence | Missing locally |
| `cv_results.json` | Hyperparameter configurations and per-fold scores | Missing locally |
| `run_config.json` | Run settings and reproducibility metadata | Missing locally |
| `champion_subgroups.json` | Champion metrics by community, year, and label source | Existing download added; confirm it belongs to this run |

Also download these small metadata files if available:

```text
models/bert/training_metadata.json
models/roberta/training_metadata.json
models/deberta/training_metadata.json
embedding_config.json
```

The transformer metadata records checkpoints, token limits, optimizer settings, truncation counts, and training losses. Model weights are not required to publish result tables. They are needed separately if you want to rerun inference.

## Package the small original artifacts

Run this in a Rivanna terminal. It checks the six required files and creates a fresh temporary export directory without changing the training run:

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
with tarfile.open(archive, 'w:gz') as bundle:
    for name in required + optional:
        if (run / name).is_file():
            bundle.add(run / name, arcname=name)
print('Download this file:', archive)
PY
```

Download the printed `.tar.gz` through the Rivanna file browser or your usual transfer client. Do not upload the whole `runs/` folder: it can contain post-level inputs, prediction records, and large checkpoints. The packaging command includes only the listed aggregate/configuration artifacts.

## Check before adding the originals

- `evaluation.json`: every model has `n = 513` and `positives = 168`; champion is `roberta`.
- `champion.json`: model `roberta`, threshold `0.70`, selection by validation positive-class F1.
- RoBERTa: F1 `0.8059701492537313`, AUROC `0.9360248447204969`, confusion matrix `[[313, 32], [33, 135]]`.
- `validation.json` and `cv_results.json`: same run/configuration as the evaluation; do not substitute a later experiment.
- Review configuration/metadata for credentials or private information before publication. Keep post IDs, text, split manifests, and per-post predictions out of this aggregate result bundle.

Place verified originals in `01 data/relevance_classifier/` and update `provenance.json` to record their source and hashes. Keep downloaded archives outside Git. Private reproduction may additionally require `split_manifest.jsonl`, model weights/tokenizers, and post-level predictions; those are not part of this public result request.
