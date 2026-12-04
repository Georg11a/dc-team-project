"""Make a separate, clean downstream notebook folder after full DeBERTa scoring."""
import argparse
import json
from pathlib import Path
import shutil

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='/scratch/wsn4bd/distributed_computing_labs/scripts_v1')
    args=parser.parse_args()
    project=Path(args.project)
    source=project/'ai_work_theme_analysis'
    target=project/'ai_work_theme_analysis_deberta'
    result=project/'runs/deberta_full_raw_v1'
    summary=json.loads((result/'summary.json').read_text())
    if summary.get('status')!='COMPLETED':
        raise RuntimeError('Finish full-corpus DeBERTa inference first.')
    corpus=result/'relevant_posts_deberta_10communities.jsonl'
    if not corpus.is_file() or summary.get('selected_relevant',0)==0:
        raise RuntimeError('Missing/empty relevant corpus; inspect inference output.')
    patched=Path(__file__).resolve().parent/'nb06_community_classifier_cv_macro.ipynb'
    assert patched.is_file()
    for stem in ('nb01_', 'nb02_', 'nb03_', 'nb04_', 'nb05_'):
        assert list(source.glob(stem+'*.ipynb')), f'Missing {stem} notebook in {source}'
    if target.exists():
        raise FileExistsError(f'{target} already exists; inspect it before creating a new analysis folder.')
    target.mkdir()
    (target/'data').mkdir()
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name.startswith('nb06'):
            continue
        if path.suffix=='.ipynb':
            notebook=json.loads(path.read_text())
            for cell in notebook['cells']:
                if cell['cell_type']=='code':
                    cell['outputs']=[]; cell['execution_count']=None
            notice={'cell_type':'markdown','metadata':{},'source':[
                '# DeBERTa corpus rerun\n',
                f'Input has {summary["selected_relevant"]:,} model-selected posts.\n',
                'Legacy narrative numbers (including 26,343 and named-theme conclusions) must be updated from this run.\n',
                'The original model label definition still applies; changing model does not broaden relevance.\n']}
            notebook['cells'].insert(0,notice)
            if not any('JAVA_HOME' in ''.join(c.get('source',[])) for c in notebook['cells'] if c['cell_type']=='code'):
                notebook['cells'].insert(1,dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=[
                    'import os, sys\n',
                    'import jdk4py\n',
                    'os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)\n',
                    'os.environ["PATH"] = os.environ["JAVA_HOME"] + "/bin:" + os.environ["PATH"]\n',
                    'os.environ["PYSPARK_PYTHON"] = sys.executable\n']))
            (target/path.name).write_text(json.dumps(notebook,ensure_ascii=False,indent=1))
        elif path.suffix=='.py' or path.name in ('theme_reference.json','requirements.txt'):
            shutil.copy2(path,target/path.name)
    shutil.copy2(patched,target/'nb06_community_classifier_cv_macro.ipynb')
    shutil.copy2(patched.with_suffix('.py'),target/'nb06_community_classifier_cv_macro.py')
    (target/'data/relevant_posts_final_10communities.jsonl').symlink_to(corpus.resolve())
    (target/'CORPUS_PROVENANCE.json').write_text(json.dumps(summary,indent=2))
    print('CREATED:',target)
    print('Run nb01 -> nb02 -> nb03 -> nb04 -> nb05 -> nb06_cv_macro -> nb07, if present.')
    print('Restart each notebook kernel before Run All; preserve JAVA_HOME initialization.')
    print('No old out/ or fig/ directories were copied.')

if __name__=='__main__':
    main()
