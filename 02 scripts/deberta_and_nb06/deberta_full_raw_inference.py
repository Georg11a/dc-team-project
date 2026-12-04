"""Rescore all ten communities with the LOCAL FINE-TUNED DeBERTa from Notebook 02.

No model download, retraining, keyword prefilter, or test-based threshold selection.
JSONL and tar.gz/jsonl.gz input, ID deduplication, restartable SQLite checkpoints.
See RUN_ON_RIVANNA.txt. Invoke main([...]) from the companion notebook or CLI.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tarfile
import time

PROJECT_DEFAULT = '/scratch/wsn4bd/distributed_computing_labs/scripts_v1'
RUN_NAME = 'final_labels_2650_cdfad2dd230b4fbd94cfc19c53bea94e'
COMMUNITIES = ['cscareerquestions', 'ExperiencedDevs', 'Accounting', 'graphic_design',
               'UXDesign', 'Lawyertalk', 'LawFirm', 'Teachers', 'nursing', 'medicine']
CANONICAL = {s.lower(): s for s in COMMUNITIES}
VERSION = 1


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def text_of(row):
    # EXACT preprocessing from Notebook 02; do not apply downstream Spark cleaning.
    def clean(value):
        return '' if value in (None, '[removed]', '[deleted]') else str(value)
    return (clean(row.get('title')) + '\n' + clean(row.get('selftext', row.get('body')))).strip()


def normalize(row):
    if not isinstance(row, dict):
        raise ValueError('Expected one JSON object per line')
    post_id = str(row.get('id') or row.get('post_id') or row.get('name') or '')
    if post_id.startswith('t3_'):
        post_id = post_id[3:]
    if not re.fullmatch(r'[A-Za-z0-9]+', post_id):
        raise ValueError(f'Invalid Reddit submission ID: {post_id!r}')
    subreddit = str(row.get('subreddit', '')).removeprefix('r/').lower()
    if subreddit not in CANONICAL:
        raise ValueError(f'Unexpected/missing subreddit: {subreddit!r}')
    created = float(row['created_utc'])
    if not math.isfinite(created):
        raise ValueError('Invalid created_utc')
    # Keep the schema nb01 expects; do not carry legacy relevance decisions forward.
    item = dict(post_id=post_id, subreddit=CANONICAL[subreddit],
                title=str(row.get('title') or ''),
                body=str(row.get('selftext', row.get('body')) or ''),
                text=text_of(row), created_utc=created,
                date=datetime.fromtimestamp(created, timezone.utc).isoformat())
    payload = json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return item, payload, hashlib.sha256(payload.encode()).hexdigest()


def discover(raw):
    # Directly under data/raw, matching the original nb00 glob. Archives can contain subfolders.
    plain = sorted(raw.glob('*.jsonl'))
    compressed = sorted(p for p in raw.iterdir() if p.is_file() and
                        (p.name.endswith('.tar.gz') or p.name.endswith('.tgz') or p.name.endswith('.jsonl.gz')))
    paths = plain + compressed  # plain files take precedence if duplicate copies differ
    if not paths:
        raise FileNotFoundError(f'No JSONL or supported archives in {raw}')
    return paths


def streams(path):
    if path.name.endswith(('.tar.gz', '.tgz')):
        # Stream members; never extract or trust archive paths. Ignore coverage/Apple sidecars.
        with tarfile.open(path, 'r|gz') as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name.endswith('.jsonl') and not name.startswith('._'):
                    # Iterate byte lines BEFORE decoding. codecs.StreamReader uses
                    # str.splitlines(), which also splits legal JSON string content
                    # such as U+0085/U+2028/U+2029 into invalid partial records.
                    with archive.extractfile(member) as f:
                        yield member.name, (line.decode('utf-8-sig' if i == 0 else 'utf-8')
                                            for i, line in enumerate(f))
    else:
        opener = gzip.open if path.name.endswith('.gz') else open
        with opener(path, 'rt', encoding='utf-8-sig') as f:
            yield path.name, f


def connect(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS posts (
          post_id TEXT PRIMARY KEY, subreddit TEXT NOT NULL, payload TEXT NOT NULL,
          payload_hash TEXT NOT NULL, source TEXT NOT NULL, score REAL,
          label_split TEXT);
        CREATE TABLE IF NOT EXISTS sources (path TEXT PRIMARY KEY, stats TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS pending ON posts(post_id) WHERE score IS NULL;
    ''')
    return db


def ingest(db, paths):
    completed = {r[0] for r in db.execute('SELECT path FROM sources')}
    for path in paths:
        if str(path) in completed:
            continue
        stats = Counter()
        print('INGEST:', path.name, flush=True)
        # An interrupted file is rolled back and reread; completed files are skipped on resume.
        with db:
            for member, f in streams(path):
                stats['jsonl_members'] += 1
                source = f'{path.name}::{member}'
                for line_no, line in enumerate(f, 1):
                    if not line.strip():
                        stats['blank_lines'] += 1
                        continue
                    try:
                        item, payload, digest = normalize(json.loads(line))
                    except Exception as exc:
                        raise ValueError(f'{source}:{line_no}: {exc}') from exc
                    stats['records_seen'] += 1
                    cursor = db.execute('INSERT OR IGNORE INTO posts(post_id,subreddit,payload,payload_hash,source) VALUES (?,?,?,?,?)',
                                        (item['post_id'], item['subreddit'], payload, digest, source))
                    if cursor.rowcount:
                        stats['unique_added'] += 1
                        stats['empty_text_added'] += int(not item['text'])
                    else:
                        stats['duplicate_ids'] += 1
                        old = db.execute('SELECT payload_hash,subreddit FROM posts WHERE post_id=?', (item['post_id'],)).fetchone()
                        if old[1] != item['subreddit']:
                            raise ValueError(f'ID {item["post_id"]} has conflicting communities')
                        stats['duplicate_payload_conflicts'] += int(old[0] != digest)
            stats['sha256'] = sha_file(path)
            db.execute('INSERT INTO sources VALUES (?,?)', (str(path), json.dumps(dict(stats))))
        print(' ', {k:v for k,v in stats.items() if k != 'sha256'}, flush=True)
    counts = dict(db.execute('SELECT subreddit,COUNT(*) FROM posts GROUP BY subreddit'))
    if set(counts) != set(COMMUNITIES):
        raise ValueError(f'Ten-community check failed: {counts}')
    print('UNIQUE RAW POSTS:', sum(counts.values()), counts, flush=True)
    return counts


def read_training_provenance(db, experiment):
    path = experiment / 'split_manifest.jsonl'
    if not path.exists():
        return
    with db, path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                post_id = str(r.get('id', r.get('post_id', ''))).removeprefix('t3_')
                db.execute('UPDATE posts SET label_split=? WHERE post_id=?', (str(r.get('split', 'unknown')), post_id))


def load_model(model_dir, metadata, device):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use a GPU Jupyter session/PyTorch kernel; no CPU fallback is automatic.')
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                              use_fast=metadata['use_fast_tokenizer'])
    dtype_key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
    # output_loading_info ensures we never silently use a newly initialized classifier.
    model, info = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, output_loading_info=True, **{dtype_key: torch.float32})
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
        raise ValueError(f'Checkpoint did not load completely: {info}')
    if model.config.num_labels != 2:
        raise ValueError('Expected the two-class fine-tuned relevance classifier')
    model.to(device).eval()
    return model, tokenizer, dict(torch=torch.__version__, transformers=transformers.__version__,
        device=device, gpu=torch.cuda.get_device_name() if device=='cuda' else None,
        precision='float32', positive_class_index=1, loading_info=info)


def score_pending(db, model, tokenizer, metadata, batch_size, device):
    import torch
    pending = db.execute('SELECT COUNT(*) FROM posts WHERE score IS NULL').fetchone()[0]
    total = db.execute('SELECT COUNT(*) FROM posts').fetchone()[0]
    start = time.monotonic(); newly_scored = 0; last_print = start
    print(f'SCORING: {pending:,} pending / {total:,} unique posts; batch={batch_size}', flush=True)
    while True:
        rows = db.execute('SELECT post_id,payload FROM posts WHERE score IS NULL ORDER BY post_id LIMIT ?',
                          (batch_size,)).fetchall()
        if not rows:
            break
        texts = [json.loads(r[1])['text'] for r in rows]
        inputs = None; logits = None
        try:
            with torch.inference_mode():
                inputs = tokenizer(texts, padding=True, truncation=True,
                                   max_length=metadata['max_length'], return_tensors='pt')
                inputs = {k:v.to(device) for k,v in inputs.items()}
                logits = model(**inputs).logits
                if not torch.isfinite(logits).all():
                    raise ValueError(f'Nonfinite logits at IDs {[r[0] for r in rows]}')
                scores = logits.float().softmax(dim=-1)[:,1].cpu().tolist()
        except torch.cuda.OutOfMemoryError:
            del inputs, logits
            if device != 'cuda' or batch_size == 1:
                raise
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            print('GPU OOM: reducing batch size to', batch_size, flush=True)
            continue
        with db:
            db.executemany('UPDATE posts SET score=? WHERE post_id=?',
                           [(float(s),r[0]) for r,s in zip(rows,scores)])
        newly_scored += len(rows)
        now = time.monotonic()
        if now-last_print >= 30 or newly_scored==pending:
            rate = newly_scored / max(now-start, .001)
            print(f'{total-pending+newly_scored:,}/{total:,} | {rate:.1f} posts/s | '
                  f'ETA {(pending-newly_scored)/max(rate,.001)/3600:.2f} h', flush=True)
            last_print = now


def export(db, output, threshold, model_dir):
    if db.execute('SELECT COUNT(*) FROM posts WHERE score IS NULL').fetchone()[0]:
        raise RuntimeError('Some posts remain unscored; no final export was written')
    relevant = output / 'relevant_posts_deberta_10communities.jsonl'
    all_scores = output / 'all_post_scores.jsonl'
    counts = Counter(); selected = Counter()
    rel_tmp = relevant.with_suffix('.jsonl.tmp'); scores_tmp = all_scores.with_suffix('.jsonl.tmp')
    with rel_tmp.open('w',encoding='utf-8') as fout, scores_tmp.open('w',encoding='utf-8') as sout:
        for post_id, sub, payload, source, score, split in db.execute(
                'SELECT post_id,subreddit,payload,source,score,label_split FROM posts ORDER BY post_id'):
            keep = score >= threshold
            counts[sub] += 1; selected[sub] += int(keep)
            decision = dict(post_id=post_id, subreddit=sub, relevance_score=score,
                            threshold=threshold, predicted_relevant=keep,
                            source=source, original_labeled_split=split)
            sout.write(json.dumps(decision,ensure_ascii=False)+'\n')
            if keep:
                item = json.loads(payload)
                item.update(decision)
                item.update(label_source='deberta_finetuned_model_prediction',
                            decision_method='deberta_validation_threshold',
                            model_path=str(model_dir))
                fout.write(json.dumps(item,ensure_ascii=False)+'\n')
    rel_tmp.replace(relevant); scores_tmp.replace(all_scores)
    with (output/'counts_by_community.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['subreddit','unique_raw_posts','selected_relevant','selected_pct'])
        for sub in COMMUNITIES:
            writer.writerow([sub,counts[sub],selected[sub],100*selected[sub]/counts[sub]])
    summary = dict(status='COMPLETED', unique_raw_posts=sum(counts.values()),
        selected_relevant=sum(selected.values()), threshold=threshold,
        communities=dict(counts), relevant_by_community=dict(selected),
        relevant_jsonl=str(relevant), scores_jsonl=str(all_scores),
        model_only=True, manual_overrides_added=False,
        completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(output/'summary.json', summary)
    print(json.dumps(summary,indent=2), flush=True)
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default=PROJECT_DEFAULT)
    parser.add_argument('--model-dir')
    parser.add_argument('--raw-dir')
    parser.add_argument('--output-dir')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--prepare-only',action='store_true',help='Ingest/check all raw inputs without loading the GPU model')
    args=parser.parse_args(argv)
    if args.batch_size<1:
        parser.error('batch-size must be >=1')
    project=Path(args.project).resolve()
    raw=Path(args.raw_dir).resolve() if args.raw_dir else project/'data/raw'
    model_dir=Path(args.model_dir).resolve() if args.model_dir else project/'runs'/RUN_NAME/'models/deberta'
    output=Path(args.output_dir).resolve() if args.output_dir else project/'runs/deberta_full_raw_v1'
    experiment=model_dir.parent.parent
    metadata=json.loads((model_dir/'training_metadata.json').read_text())
    if metadata.get('model_name')!='deberta' or metadata.get('training_records',0)<=0:
        raise ValueError('Expected locally saved, fine-tuned DeBERTa with training provenance')
    if not (model_dir/'model.safetensors').is_file() or not (model_dir/'tokenizer_config.json').is_file():
        raise FileNotFoundError('Missing fine-tuned weights/tokenizer in model-dir')
    validation=experiment/'validation.json'
    threshold=float(json.loads(validation.read_text())['deberta']['metrics']['threshold'])
    if not 0<threshold<1:
        raise ValueError('Invalid validation threshold')
    paths=discover(raw)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('CHECKPOINT:', model_dir, '\nVALIDATION THRESHOLD:',threshold,flush=True)
        config=dict(version=VERSION, raw_dir=str(raw), model_dir=str(model_dir),
            threshold=threshold, metadata=metadata, positive_class_index=1,
            validation_sha256=sha_file(validation),
            model_files={p.name:sha_file(p) for p in sorted(model_dir.iterdir()) if p.is_file()},
            sources=[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths],
            deduplication='Reddit submission ID; plain files first, then sorted archives; first copy wins',
            selection_note='Additional DeBERTa analysis motivated after examining test results; not a new blind evaluation')
        config_file=output/'run_config.json'
        if config_file.exists():
            if json.loads(config_file.read_text())!=config:
                raise ValueError('Resume configuration changed. Use a NEW --output-dir; do not mix runs.')
        else:
            write_json(config_file,config)
        db=connect(output/'progress.sqlite')
        try:
            counts=ingest(db,paths)
            read_training_provenance(db,experiment)
            write_json(output/'input_audit.json',dict(unique_by_community=counts,
                sources=[dict(path=p,**json.loads(s)) for p,s in db.execute('SELECT path,stats FROM sources ORDER BY path')]))
            if args.prepare_only:
                print('PREPARED. Rerun without --prepare-only to score all unique posts.',flush=True)
                return
            pending=db.execute('SELECT COUNT(*) FROM posts WHERE score IS NULL').fetchone()[0]
            if pending:
                model,tokenizer,runtime=load_model(model_dir,metadata,args.device)
                write_json(output/'runtime.json',runtime)
                score_pending(db,model,tokenizer,metadata,args.batch_size,args.device)
            return export(db,output,threshold,model_dir)
        finally:
            db.close()


if __name__=='__main__':
    main()
