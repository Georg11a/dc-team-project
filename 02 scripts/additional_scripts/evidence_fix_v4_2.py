"""Run in the recovery notebook namespace after its core cell.
No model reload. Only reversible quote formatting is repaired, with an audit log.
Taxonomy, original source, claim count and strict evidence validation are unchanged.
"""
if not all(k in globals() for k in ['RESPONSE_SCHEMA','validate_claims','infer_one']):
    raise RuntimeError('Run recovery notebook sections 1–4 before applying this patch.')

EVIDENCE_FIX_VERSION='evidence-format-summary-bound-v4.2'
RESPONSE_SCHEMA['properties']['claims']['items']['properties']['summary']['maxLength']=400
RESPONSE_SCHEMA['properties']['ambiguities']['items']['maxLength']=300
if EVIDENCE_FIX_VERSION not in PROMPT:
    PROMPT+='\n'+EVIDENCE_FIX_VERSION+': summary must be one concise sentence (at most 400 characters). '
    PROMPT+='Do not repeat explanations. Each ambiguity is at most 300 characters. '
    PROMPT+='Evidence contains only source characters, without added surrounding quotation marks. '
    PROMPT+='Questions are questions; do not speculate about linked articles that are absent from the source.'

if '_pre_v42_validate_claims' not in globals():
    _pre_v42_validate_claims=validate_claims

def exact_quote_format_repair(q,text):
    if not isinstance(q,str): return q,None
    if q in text: return q,None  # Never reinterpret a literal backslash already present in source.
    candidates={q.strip()}
    for _ in range(2):
        for s in list(candidates):
            if len(s)>=2 and s[0]==s[-1] and s[0] in ['"',"'"]:
                candidates.add(s[1:-1].strip())
            if '\\n' in s or '\\r' in s or '\\t' in s:
                candidates.add(s.replace('\\r\\n','\n').replace('\\n','\n')
                               .replace('\\r','\r').replace('\\t','\t').strip())
    matches={s for s in candidates if len(s.strip())>=12 and text.count(s)==1}
    if len(matches)!=1: return q,None  # No fuzzy matching or semantic substitution.
    fixed=matches.pop()
    return fixed,{'generated_evidence':q,'exact_source_evidence':fixed,
                  'method':'wrapper/edge-whitespace/literal-line-escape; unique exact source match'}

def validate_claims(obj,text):
    import copy
    obj=copy.deepcopy(obj);repairs=[]
    if isinstance(obj,dict) and isinstance(obj.get('claims'),list):
        for i,c in enumerate(obj['claims']):
            if isinstance(c,dict):
                fixed,record=exact_quote_format_repair(c.get('evidence'),text)
                if record:
                    c['evidence']=fixed;record['claim_index']=i;repairs.append(record)
    checked=_pre_v42_validate_claims(obj,text)
    checked['evidence_format_repairs']=repairs
    return checked

def infer_one(r,extractor,raw_dir,audit=True):
    text=source_text(r);passages=extractor.passages(text);claims=[];ambiguities=[];repairs=[]
    for i,(offset,part) in enumerate(passages):
        prior=None
        for stage in range(2 if audit else 1):
            err=None;result=None
            for attempt in range(3):
                raw=''
                # Avoid attaching an earlier post's truncated output to this failure.
                extractor.last_truncated_response=None
                try:
                    raw=extractor.generate(messages(part,prior,err))
                    result=validate_claims(parse_response(raw),part)
                    write_json(Path(raw_dir)/f'{r["id"]}_{i}_{stage}_{attempt}.json',
                        {'response':raw,'valid_structure':True,
                         'evidence_format_repairs':result['evidence_format_repairs'],
                         'repair_protocol':EVIDENCE_FIX_VERSION})
                    repairs.extend(dict(x,passage=i,stage=stage,attempt=attempt)
                                   for x in result['evidence_format_repairs'])
                    break
                except (ValueError,TypeError,KeyError,json.JSONDecodeError) as e:
                    err=str(e)
                    write_json(Path(raw_dir)/f'{r["id"]}_{i}_{stage}_{attempt}.json',
                        {'response':raw or getattr(extractor,'last_truncated_response',None),
                         'error':err,'repair_protocol':EVIDENCE_FIX_VERSION})
            if result is None:raise ValueError(f'Passage {i}, stage {stage}: {err}')
            prior={'claims':[{k:c[k] for k in CLAIM_KEYS} for c in result['claims']],
                   'ambiguities':result['ambiguities']}
        for c in result['claims']:
            c['evidence_start']+=offset;c['evidence_end']+=offset
            if text[c['evidence_start']:c['evidence_end']]!=c['evidence']:
                raise ValueError('Offset mismatch')
            claims.append(c)
        ambiguities.extend(result['ambiguities'])
    unique={digest({k:v for k,v in c.items() if k not in ['claim_id','summary']}):c for c in claims}
    return {'claims':list(unique.values()),'ambiguities':ambiguities,'passage_n':len(passages),
        'needs_review':bool(ambiguities) or bool(repairs) or len(passages)>1,
        'human_validated':False,'evidence_format_repairs':repairs,
        'repair_protocol':EVIDENCE_FIX_VERSION,
        'context_note':'Overlapping passages; cross-passage interpretation needs review'
            if len(passages)>1 else 'Full post in model context'}

if 'extractor' in globals() and hasattr(extractor,'runtime'):
    extractor.runtime['evidence_fix']=EVIDENCE_FIX_VERSION
print('v4.2 applied: exact-source quote format recovery; bounded summaries; no model reload.')
