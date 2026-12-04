# %% [markdown]
# # 06 — Community classification: select by training-only CV Macro F1
#
# Run this notebook in `ai_work_theme_analysis/`, using the PyTorch 2.9.0 kernel.
# Input: `out/posts_clean.parquet`, produced by nb01 from YOUR chosen relevant corpus.
# This is ten-class community prediction, not the binary relevance task in Notebook 02.
#
# Protocol: grouped approximately 80/20 development/test split; three grouped CV
# folds inside development; choose both model family and hyperparameters by mean
# CV Macro F1; save the choice; refit on development; evaluate ONLY that model on test.
# Vocabulary, IDF, domain masking, LDA, scaling, feature selection and class weights
# are learned separately from each fold's training partition. The full-corpus mask
# and named themes from nb03–05 are deliberately NOT used as classifier inputs.
#
# Duplicate groups use identical normalized `clean` text; near duplicates are not
# fully detected. This is a corrected rerun of previously explored data, not a new
# blind external validation. Results are conditional on the upstream relevance filter.
# Old output files are preserved. Each execution writes to a fresh timestamped run.

# %%
import os, sys, json, time, hashlib, subprocess
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
try:
    import jdk4py
    os.environ['JAVA_HOME'] = str(jdk4py.JAVA_HOME)
except ImportError:
    if not os.environ.get('JAVA_HOME'):
        raise RuntimeError('Use the PyTorch 2.9.0 kernel with jdk4py, or set JAVA_HOME to Java 17.')
os.environ['PATH'] = str(Path(os.environ['JAVA_HOME']) / 'bin') + os.pathsep + os.environ['PATH']
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
subprocess.run([str(Path(os.environ['JAVA_HOME']) / 'bin/java'), '-version'], check=True)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def show_saved_plot(path):
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            from IPython.display import display, Image
            display(Image(filename=str(path)))
    except ImportError:
        pass
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import CountVectorizerModel, IDF, StopWordsRemover, VectorAssembler, StandardScaler, UnivariateFeatureSelector
from pyspark.ml.clustering import LDA
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier

PROJECT = Path.cwd()
INPUT = Path(os.environ.get('NB06_INPUT', str(PROJECT / 'out/posts_clean.parquet'))).resolve()
assert INPUT.exists(), f'Run nb01 first, or set NB06_INPUT: {INPUT}'
SEED = 42
N_FOLDS = 3
N_CORES = int(os.environ.get('NB06_CORES', os.environ.get('SLURM_CPUS_PER_TASK', '4')))
DRIVER_MEMORY = os.environ.get('NB06_DRIVER_MEMORY', '5g')
SMOKE = os.environ.get('NB06_SMOKE_TEST', '0') == '1'  # synthetic testing ONLY
RUN = PROJECT / 'out' / 'nb06_cv_macro' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
RUN.mkdir(parents=True, exist_ok=False)
FIG = RUN / 'fig'; FIG.mkdir()
def write_json(name, value):
    (RUN / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
if SparkSession.getActiveSession() is not None:
    raise RuntimeError('Restart this notebook kernel first; do not reuse another notebook Spark session.')
spark = (SparkSession.builder.appName('nb06-cv-macro').master(f'local[{N_CORES}]')
         .config('spark.driver.memory', DRIVER_MEMORY)
         .config('spark.sql.shuffle.partitions', '16')
         .config('spark.sql.session.timeZone', 'UTC')
         .config('spark.ui.showConsoleProgress', 'false').getOrCreate())
spark.sparkContext.setLogLevel('ERROR')
SUB_ORDER = ['cscareerquestions','ExperiencedDevs','Accounting','graphic_design','UXDesign',
             'Lawyertalk','LawFirm','Teachers','nursing','medicine']
LABELS = sorted(SUB_ORDER)
OCC = dict(zip(SUB_ORDER, ['Software','Software','Accounting','Design','Design','Law','Law','Teaching','Medicine','Medicine']))
print('RESULT DIRECTORY:', RUN, flush=True)
write_json('run_config.json', dict(input=str(INPUT), seed=SEED, folds=N_FOLDS,
    selection_metric='mean CV macro F1 across all 10 fixed labels', cores=N_CORES,
    spark_version=spark.version, python=sys.version, smoke_test=SMOKE,
    duplicate_group='SHA256 of whitespace-normalized lowercase clean text',
    provenance='Corrected rerun; not a fresh blind external validation'))

# %% [markdown]
# ## 1. Freeze duplicate-group-aware splits before training
# Split metadata (IDs, community labels, duplicate hashes) is collected to the driver.
# Text features and model fitting remain in Spark. All candidates use the same folds.
# Exact duplicate texts, including those appearing in different communities, stay together.

# %%
base = (spark.read.parquet(str(INPUT)).where('tm_ok = 1')
    .select(F.col('post_id').cast('string').alias('post_id'), 'subreddit', 'clean', 'tokens_tm', 'n_words'))
assert base.where(F.col('post_id').isNull() | F.col('clean').isNull() | F.col('tokens_tm').isNull()).count() == 0
assert base.where(~F.col('subreddit').isin(SUB_ORDER)).count() == 0
assert base.select('post_id').distinct().count() == base.count(), 'Duplicate post_id; fix input before splitting.'
norm = F.trim(F.regexp_replace(F.lower('clean'), r'\s+', ' '))
assert base.where(F.length(norm) == 0).count() == 0
label_map = F.create_map(*[F.lit(x) for i,s in enumerate(LABELS) for x in (s,float(i))])
occ_map = F.create_map(*[F.lit(x) for s,o in OCC.items() for x in (s,o)])
base = (base.withColumn('group_id', F.sha2(norm,256)).withColumn('label', label_map[F.col('subreddit')])
        .withColumn('occupation', occ_map[F.col('subreddit')]).withColumn('log_len', F.log1p('n_words')))
meta = base.select('post_id','subreddit','label','group_id').orderBy('post_id').toPandas()
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
dev_i, test_i = next(outer.split(meta, meta.label, meta.group_id))
meta['split'] = 'test'; meta.loc[dev_i,'split'] = 'development'; meta['cv_fold'] = -1
dev_meta = meta.iloc[dev_i]
inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for k, (_, val_i) in enumerate(inner.split(dev_meta,dev_meta.label,dev_meta.group_id)):
    meta.loc[dev_meta.index[val_i],'cv_fold'] = k
assert meta.groupby('group_id')['split'].nunique().max() == 1
assert meta[meta.split=='development'].groupby('group_id').cv_fold.nunique().max() == 1
for name, part in [('development',meta.iloc[dev_i]),('test',meta.iloc[test_i])]:
    assert set(part.subreddit)==set(SUB_ORDER), f'{name} missing classes; more independent groups are needed.'
for k in range(N_FOLDS):
    for mask in [(meta.split=='development') & (meta.cv_fold==k), (meta.split=='development') & (meta.cv_fold!=k)]:
        assert set(meta.loc[mask,'subreddit'])==set(SUB_ORDER), f'Fold {k} missing classes.'
meta.to_csv(RUN/'split_manifest.csv',index=False)
write_json('split_summary.json', dict(rows=len(meta), groups=int(meta.group_id.nunique()),
    manifest_sha256=hashlib.sha256((RUN/'split_manifest.csv').read_bytes()).hexdigest(),
    counts=meta.groupby(['split','subreddit']).size().unstack(fill_value=0).to_dict(orient='index')))
assignment = spark.createDataFrame([(str(r.post_id),str(r.split),int(r.cv_fold)) for r in meta.itertuples()],
                                  'post_id string, split string, cv_fold int')
data = base.join(F.broadcast(assignment),'post_id').cache()
development = data.where("split = 'development'")
print(pd.crosstab(meta.subreddit,meta.split), flush=True)

# %% [markdown]
# ## 2. Feature fitting helpers — training partition only
# The domain mask uses the original nb03 rule (z > 6 and normalized occupation
# share > 0.60), but is recomputed from each training fold, not from the full corpus.
# A fixed vocabulary order and partition layout reduce avoidable LDA variability.

# %%
KEEP = set('ai chatgpt llm genai copilot claude gemini agent agents agentic prompt prompting midjourney firefly ai_generated vibe_coding automation automate automated tools tool jobs job career replace replaced replacing cheat cheated cheating plagiarism hiring hire hired layoffs laid offshoring outsourcing entry junior junior_dev bubble agi ceo ceos management productivity candidates applicants ats interview interviews resume ethics ethical privacy liability accuracy errors hallucinate hallucination hallucinations hallucinated juniors detection students patients clients learn learning skills future slop detector detectors machine_learning'.split())
def ordered(frame):
    return frame.repartition(16,'post_id').sortWithinPartitions('post_id')
def vocabulary(frame, col, limit, min_df, max_fraction=1.0):
    n = frame.count()
    counts = (frame.select(F.explode(F.array_distinct(col)).alias('term')).groupBy('term').count()
              .where((F.col('count')>=min_df) & (F.col('count')<=max_fraction*n))
              .orderBy(F.desc('count'),F.asc('term')).limit(limit))
    words = [r.term for r in counts.collect()]
    assert len(words)>=2, 'Too few training vocabulary terms; inspect the input.'
    return words
def learn_mask(frame):
    vocab = vocabulary(frame,'tokens_tm',6000,2 if SMOKE else 15,0.4)
    terms = spark.createDataFrame([(w,) for w in vocab], 'term string')
    counts = (frame.select('occupation',F.explode('tokens_tm').alias('term'))
              .join(F.broadcast(terms),'term').groupBy('term','occupation').count().toPandas())
    c = counts.pivot(index='term',columns='occupation',values='count').fillna(0)
    y = c.to_numpy(dtype=float); totals = y.sum(axis=1); alpha = 500.0*totals/totals.sum()
    rates = y/y.sum(axis=0,keepdims=True); shares = rates/rates.sum(axis=1,keepdims=True)
    chosen = set()
    for j in range(y.shape[1]):
        a,b = y[:,j],totals-y[:,j]
        delta = np.log((a+alpha)/(a.sum()+500-a-alpha))-np.log((b+alpha)/(b.sum()+500-b-alpha))
        z = delta/np.sqrt(1/(a+alpha)+1/(b+alpha))
        chosen.update(c.index[(z>6)&(shares[:,j]>0.6)])
    return sorted(chosen-KEEP)
def weights(frame):
    counts = {r.subreddit:r['count'] for r in frame.groupBy('subreddit').count().collect()}
    assert set(counts)==set(LABELS)
    n = sum(counts.values())
    wm = F.create_map(*[F.lit(x) for s,c in counts.items() for x in (s,n/(len(LABELS)*c))])
    return frame.withColumn('w',wm[F.col('subreddit')]),counts
def fit_features(train, tag):
    train = ordered(train)
    mask = learn_mask(train)
    remover = StopWordsRemover(inputCol='tokens_tm',outputCol='tokens_theme',stopWords=mask)
    full_vocab = vocabulary(train,'tokens_tm',8000,2 if SMOKE else 5)
    theme_vocab = vocabulary(remover.transform(train),'tokens_theme',5000,2 if SMOKE else 15,0.4)
    stages = [
        CountVectorizerModel.from_vocabulary(full_vocab,inputCol='tokens_tm',outputCol='tf'),
        IDF(inputCol='tf',outputCol='tfidf'), remover,
        CountVectorizerModel.from_vocabulary(theme_vocab,inputCol='tokens_theme',outputCol='tf_theme'),
        LDA(k=3 if SMOKE else 18,maxIter=2 if SMOKE else 60,optimizer='online',seed=SEED,
            featuresCol='tf_theme',topicDistributionCol='themes',subsamplingRate=0.1,
            learningOffset=64.0,optimizeDocConcentration=True),
        VectorAssembler(inputCols=['themes','log_len'],outputCol='bench_raw'),
        StandardScaler(inputCol='bench_raw',outputCol='bench',withMean=True,withStd=True),
        UnivariateFeatureSelector(featuresCol='tfidf',outputCol='tfidf_sel',labelCol='label',selectionMode='numTopFeatures')
            .setFeatureType('continuous').setLabelType('categorical').setSelectionThreshold(min(1000,len(full_vocab))),
        VectorAssembler(inputCols=['tfidf_sel','bench'],outputCol='rf_feats')]
    fm = Pipeline(stages=stages).fit(train)
    write_json(f'{tag}_features.json',dict(mask=mask,vocabulary=full_vocab,theme_vocabulary=theme_vocab,
        training_rows=train.count(),fit_scope=tag))
    return fm
def macro_from_counts(entries, n_classes):
    cm = np.zeros((n_classes,n_classes),dtype=np.int64)
    for true,pred,count in entries: cm[int(true),int(pred)] += int(count)
    tp = np.diag(cm); denominator=cm.sum(0)+cm.sum(1)
    f1 = np.divide(2*tp,denominator,out=np.zeros(n_classes,dtype=float),where=denominator>0)
    return float(f1.mean())
def spark_macro_f1(predictions):
    entries = [(r.label,r.prediction,r['count']) for r in predictions.groupBy('label','prediction').count().collect()]
    return macro_from_counts(entries,len(LABELS))
BENCH='Benchmark LR (themes + length)'; ELASTIC='Elastic-net LR (TF-IDF)'; FOREST='Random forest (selected TF-IDF + themes)'
configs=[]
for reg in [0.0,0.01,0.1]: configs.append(dict(model=BENCH,params=dict(regParam=reg)))
for reg in [0.001,0.01,0.05,0.2]:
    for en in [0.0,0.5]: configs.append(dict(model=ELASTIC,params=dict(regParam=reg,elasticNetParam=en)))
for trees in [100,200]:
    for depth in [10,20]: configs.append(dict(model=FOREST,params=dict(numTrees=trees,maxDepth=depth)))
if SMOKE:
    configs=[dict(model=BENCH,params=dict(regParam=0.1)),dict(model=ELASTIC,params=dict(regParam=0.1,elasticNetParam=0.0)),dict(model=FOREST,params=dict(numTrees=3,maxDepth=3))]
for i,c in enumerate(configs): c['config_id']=i
def estimator(config):
    p=config['params']
    if config['model']==FOREST:
        return RandomForestClassifier(featuresCol='rf_feats',labelCol='label',weightCol='w',seed=SEED,
            featureSubsetStrategy='sqrt',subsamplingRate=0.8,maxBins=32,**p)
    return LogisticRegression(featuresCol='bench' if config['model']==BENCH else 'tfidf',labelCol='label',
        weightCol='w',family='multinomial',maxIter=3 if SMOKE else (200 if config['model']==BENCH else 100),**p)
write_json('candidate_grid.json',configs)

# %% [markdown]
# ## 3. Three-fold CV: fit features once per fold and reuse them across candidates
# This is explicit cross-validation to support true Macro F1 and training-fold-only
# masks/weights. Spark's built-in `metricName="f1"` is weighted F1, not Macro F1.
# Fold scores are checkpointed after each fit. A failed candidate stops execution.

# %%
fold_rows=[]
for k in range(N_FOLDS):
    print(f'FOLD {k+1}/{N_FOLDS}: fitting features',flush=True)
    tr,counts=weights(development.where(F.col('cv_fold')!=k))
    va=development.where(F.col('cv_fold')==k)
    fm=fit_features(tr,f'fold_{k}')
    cols=['post_id','label','bench','tfidf','rf_feats']
    xtr=fm.transform(ordered(tr)).select(*cols,'w').cache()
    xva=fm.transform(ordered(va)).select(*cols).cache()
    ntr,nva=xtr.count(),xva.count()
    try:
        for config in configs:
            start=time.time(); model=estimator(config).fit(xtr)
            score=spark_macro_f1(model.transform(xva))
            assert np.isfinite(score)
            fold_rows.append(dict(fold=k,config_id=config['config_id'],model=config['model'],
                params_json=json.dumps(config['params'],sort_keys=True),macro_f1=score,
                train_rows=ntr,validation_rows=nva,fit_and_score_seconds=time.time()-start))
            pd.DataFrame(fold_rows).to_csv(RUN/'clf_cv_fold_metrics.csv',index=False)
            print(f"  config {config['config_id']:02d}: Macro F1={score:.4f} ({time.time()-start:.1f}s)",flush=True)
    finally:
        xtr.unpersist(); xva.unpersist()
cv=(pd.DataFrame(fold_rows).groupby(['config_id','model','params_json'],as_index=False)
    .agg(cv_macro_f1=('macro_f1','mean'),cv_macro_f1_std=('macro_f1','std'),folds=('fold','nunique')))
assert (cv.folds==N_FOLDS).all()
cv=cv.sort_values(['cv_macro_f1','config_id'],ascending=[False,True])
cv.to_csv(RUN/'clf_cv_results.csv',index=False)
winner=configs[int(cv.iloc[0].config_id)]
selection=dict(model=winner['model'],config_id=winner['config_id'],params=winner['params'],
    selection_metric='mean 3-fold CV Macro F1',cv_macro_f1=float(cv.iloc[0].cv_macro_f1),
    selected_before_test_evaluation=True,tie_break='lowest predeclared config_id for exact score ties',
    selected_at_utc=datetime.now(timezone.utc).isoformat())
write_json('champion_selection.json',selection)
print(cv.to_string(index=False),flush=True)
print('FROZEN CV-SELECTED CHAMPION:',selection,flush=True)

# %% [markdown]
# ## 4. Refit the frozen winner, then evaluate the held-out test partition once
# Only the selected model is tested. No test score changes the saved model choice.
# The saved pipeline includes the fitted vocabulary, mask, IDF, LDA and feature stages.

# %%
train_all,_=weights(development)
final_features=fit_features(train_all,'final_development')
final_train=final_features.transform(ordered(train_all)).select('label','w','bench','tfidf','rf_feats').cache()
final_train.count()
try: final_classifier=estimator(winner).fit(final_train)
finally: final_train.unpersist()
final_model=PipelineModel(stages=final_features.stages+[final_classifier])
final_model.write().save(str(RUN/'model'))
assert json.loads((RUN/'champion_selection.json').read_text())==selection
test=data.where("split = 'test'")
test_predictions=(final_model.transform(ordered(test)).select('post_id','subreddit','label','prediction','probability').cache())
pred=test_predictions.toPandas()
y=pred.label.to_numpy(dtype=int); yh=pred.prediction.to_numpy(dtype=int)
prob=np.vstack([v.toArray() for v in pred.probability])
rep=classification_report(y,yh,labels=list(range(len(LABELS))),output_dict=True,zero_division=0)
occ_y=np.array([OCC[LABELS[i]] for i in y]); occ_hat=np.array([OCC[LABELS[i]] for i in yh])
result=dict(model=winner['model'],selection_metric=selection['selection_metric'],n_test=len(pred),
    accuracy=rep['accuracy'],macro_precision=rep['macro avg']['precision'],macro_recall=rep['macro avg']['recall'],
    macro_f1=rep['macro avg']['f1-score'],weighted_f1=rep['weighted avg']['f1-score'],
    macro_auroc_ovr=float(roc_auc_score(y,prob,labels=list(range(len(LABELS))),multi_class='ovr',average='macro')),
    occupation_level_accuracy=float((occ_y==occ_hat).mean()),best_params=json.dumps(winner['params']))
pd.DataFrame([result]).to_csv(RUN/'clf_test_metrics.csv',index=False)
per_class=pd.DataFrame({LABELS[i]:rep[str(i)] for i in range(len(LABELS))}).T.reindex(SUB_ORDER)
per_class.to_csv(RUN/'clf_champion_per_class.csv')
order=[LABELS.index(s) for s in SUB_ORDER]
cm=confusion_matrix(y,yh,labels=order)
pd.DataFrame(cm,index=SUB_ORDER,columns=SUB_ORDER).to_csv(RUN/'clf_champion_confusion.csv')
pred['probability']=prob.tolist(); pred.to_json(RUN/'test_predictions.jsonl',orient='records',lines=True)
write_json('test_evaluation.json',result)
test_predictions.unpersist()
print(pd.DataFrame([result]).to_string(index=False),flush=True)
print(per_class.round(4),flush=True)

# %% [markdown]
# ## 5. Plots: selection evidence uses CV; the confusion matrix uses final test predictions
# Error bars are SD across three CV folds, not confidence intervals.

# %%
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
family=cv.sort_values(['cv_macro_f1','config_id'],ascending=[False,True]).drop_duplicates('model')
fig,ax=plt.subplots(figsize=(9,4))
ax.barh(family.model,family.cv_macro_f1,xerr=family.cv_macro_f1_std,
        color=['#148578' if m==winner['model'] else '#91B4CE' for m in family.model],capsize=3)
ax.invert_yaxis(); ax.set_xlim(0,1); ax.set_xlabel('Mean 3-fold CV Macro F1 (error bars: fold SD)')
ax.set_title('Model selection uses development-set CV only')
fig.tight_layout(); fig.savefig(FIG/'fig_cv_model_comparison.png',dpi=200,bbox_inches='tight'); show_saved_plot(FIG/'fig_cv_model_comparison.png'); plt.close(fig)
cmn=cm/cm.sum(axis=1,keepdims=True)
fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(cmn,cmap='Blues',vmin=0,vmax=1)
ax.set_xticks(range(len(SUB_ORDER))); ax.set_xticklabels(SUB_ORDER,rotation=45,ha='right')
ax.set_yticks(range(len(SUB_ORDER))); ax.set_yticklabels(SUB_ORDER)
for i in range(len(SUB_ORDER)):
    for j in range(len(SUB_ORDER)):
        ax.text(j,i,f'{100*cmn[i,j]:.0f}',ha='center',va='center',fontsize=8,color='white' if cmn[i,j]>.5 else 'black')
ax.set(xlabel='Predicted community',ylabel='True community',title='Test confusion matrix: CV-selected model\n'+winner['model'])
fig.colorbar(im,ax=ax,shrink=.65).set_label('Row proportion (cell labels: %)')
fig.tight_layout(); fig.savefig(FIG/'fig_confusion_champion.png',dpi=200,bbox_inches='tight'); show_saved_plot(FIG/'fig_confusion_champion.png'); plt.close(fig)
best_family=cv[cv.model==winner['model']].copy()
fig,ax=plt.subplots(figsize=(7,4))
parsed=pd.DataFrame([json.loads(p) for p in best_family.params_json],index=best_family.index)
sense=pd.concat([best_family,parsed],axis=1)
if winner['model']==FOREST:
    for nt,d in sense.groupby('numTrees'):
        d=d.sort_values('maxDepth'); ax.plot(d.maxDepth,d.cv_macro_f1,'o-',label=f'numTrees={nt}')
    ax.set_xlabel('maxDepth')
elif winner['model']==ELASTIC:
    for en,d in sense.groupby('elasticNetParam'):
        d=d.sort_values('regParam'); ax.plot(d.regParam,d.cv_macro_f1,'o-',label=f'elasticNetParam={en}')
    ax.set_xscale('log'); ax.set_xlabel('regParam')
else:
    d=sense.sort_values('regParam'); ax.plot(d.regParam,d.cv_macro_f1,'o-',label='Benchmark LR')
    ax.set_xlabel('regParam')
ax.set_ylabel('Mean 3-fold CV Macro F1'); ax.set_title('CV-selected model: hyperparameter sensitivity'); ax.legend()
fig.tight_layout(); fig.savefig(FIG/'fig_champion_sensitivity.png',dpi=200,bbox_inches='tight'); show_saved_plot(FIG/'fig_champion_sensitivity.png'); plt.close(fig)
if winner['model']==ELASTIC:
    vocab=final_features.stages[0].vocabulary; coef=final_classifier.coefficientMatrix.toArray()
    pd.Series({LABELS[i]:', '.join(vocab[j] for j in np.argsort(-coef[i])[:12]) for i in range(len(LABELS))}).reindex(SUB_ORDER).to_csv(RUN/'clf_lr_top_terms.csv')
write_json('completion.json',dict(status='COMPLETED',completed_at_utc=datetime.now(timezone.utc).isoformat(),
    selected_model=winner['model'],results=str(RUN),smoke_test=SMOKE))
print('COMPLETED. Results:',RUN,'\nFigures:',FIG,flush=True)
spark.stop()
