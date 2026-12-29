"""Frozen Learnova held-out benchmark. Run: python -m evaluation.trust_benchmark
Use --claims-only without Ollama, or --self-test for offline software tests.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'trust_benchmark_cases.json'
CLAIM_LABELS = ('supported', 'contradicted', 'uncertain')
QUESTION_LABELS = ('supported', 'rejected', 'uncertain')
QUESTION_FIELDS = ('question_id', 'question', 'options', 'correct_option', 'explanation')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(path=DATA):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    require(data['benchmark_id'] == 'learnova_trust_v1', 'Unexpected benchmark ID')
    for section, key, labels, size, each in [
        ('claims', 'id', CLAIM_LABELS, 30, 10),
        ('questions', 'question_id', QUESTION_LABELS, 15, 5),
    ]:
        rows = data[section]
        require(len(rows) == size, 'Unexpected number of ' + section)
        require(len({r[key] for r in rows}) == size, 'Duplicate case IDs')
        require(Counter(r['expected'] for r in rows) == Counter({x: each for x in labels}),
                'Unexpected label distribution')
        require(all(isinstance(r['rationale'], str) and r['rationale'].strip() for r in rows),
                'Missing reference rationale')
    require(len({r['claim'] for r in data['claims']}) == 30, 'Duplicate claim texts')
    for c in data['claims']:
        ids = c['reference_evidence_ids']
        require(isinstance(ids, list) and len(ids) == len(set(ids)), 'Invalid reference IDs')
        require(bool(ids) == (c['expected'] != 'uncertain'), 'Missing or unexpected references')
    for q in data['questions']:
        require(len(q['options']) == 4 and len(set(q['options'])) == 4, 'Invalid options')
        require(q['correct_option'] in ('A', 'B', 'C', 'D'), 'Invalid answer key')
    return data


def pct(n, d):
    return round(100*n/d, 4) if d else None


def summarize(rows, labels):
    actual_labels = (*labels, 'conflicting', 'error') if labels == CLAIM_LABELS else (*labels, 'error')
    matrix = {e: {a: 0 for a in actual_labels} for e in labels}
    for row in rows:
        require(row['expected'] in labels and row['actual'] in actual_labels, 'Unexpected verdict')
        matrix[row['expected']][row['actual']] += 1
    matches = sum(matrix[v][v] for v in labels)
    total = len(rows)
    errors = sum(row['actual'] == 'error' for row in rows)
    decisive = sum(row['actual'] in labels[:2] for row in rows)
    correct_decisive = sum(matrix[v][v] for v in labels[:2])
    support_count = sum(r['actual'] == 'supported' for r in rows)
    adverse = labels[1]
    return {'total': total, 'matches': matches, 'exact_match_pct': pct(matches,total),
            'always_uncertain_baseline_pct': pct(sum(r['expected']=='uncertain' for r in rows),total),
            'confusion_matrix_expected_by_actual': matrix,
            'per_class_recall_pct': {v: pct(matrix[v][v], sum(matrix[v].values())) for v in labels},
            'execution_errors': errors, 'decisive_count': decisive,
            'decisive_accuracy_pct': pct(correct_decisive, decisive),
            'support_precision_pct': pct(matrix['supported']['supported'], support_count),
            'true_or_valid_withheld': sum(matrix['supported'].values())-matrix['supported']['supported'],
            'true_or_valid_falsely_rejected_or_contradicted': matrix['supported'][adverse],
            'false_or_invalid_supported': matrix[adverse]['supported'],
            'insufficient_evidence_given_decisive_verdict': sum(matrix['uncertain'][v] for v in labels[:2]),
            'nli_comparisons': sum(r.get('nli_comparisons', 0) for r in rows)}


def evaluate_claims(engine, cases, reference_map):
    rows = []
    for case in cases:
        expected = case['expected']
        gold = {reference_map[i] for i in case['reference_evidence_ids']}
        row = {'id': case['id'], 'claim': case['claim'], 'expected': expected,
               'reference_ids': sorted(gold)}
        try:
            result = engine.verify_claim(case['claim'])
            compared = [e['evidence_id'] for e in result['evidence']]
            require(result['verdict'] in (*CLAIM_LABELS, 'conflicting'), 'Unexpected claim verdict')
            row.update(actual=result['verdict'], compared_ids=compared,
                       supporting_ids=result['supporting_ids'], contradicting_ids=result['contradicting_ids'],
                       reference_hit=bool(gold & set(compared)) if gold else None,
                       nli_comparisons=len(compared))
        except Exception as exc:
            row.update(actual='error', error=f'{type(exc).__name__}: {exc}', reference_hit=False if gold else None)
        rows.append(row)
    summary = summarize(rows, CLAIM_LABELS)
    eligible = [r for r in rows if r['reference_hit'] is not None]
    summary['reference_evidence_hit_pct'] = pct(sum(r['reference_hit'] for r in eligible),len(eligible))
    return {'rows': rows, 'summary': summary}


def evaluate_questions(engine, cases, reliability):
    # Do not send reference labels, evidence IDs or rationales to the validator.
    draft = {'assessment_id':'learnova-trust-benchmark-v1', 'topic':'Functions',
             'question_count':len(cases), 'questions':[{k:r[k] for k in QUESTION_FIELDS} for r in cases]}
    result = engine.validate_assessment(draft)
    require(result['delivery_allowed'] is False, 'Unexpected assessment delivery authorization')
    reviews = {r['question_id']:r for r in result['reviews']}
    require(len(result['reviews']) == len(reviews) == len(cases) and set(reviews) == {r['question_id'] for r in cases},
            'Mismatched question review IDs')
    audit = reliability(draft, result)
    audits = {r['question_id']:r for r in audit['questions']}
    rows = []
    for case in cases:
        r = reviews[case['question_id']]
        a = audits[case['question_id']]
        require(r['delivery_allowed'] is False and a['delivery_allowed'] is False, 'Unexpected question delivery authorization')
        extraction = r.get('extraction') or {}
        reason = r.get('reason','')
        error = extraction.get('error') or (reason if reason.startswith('Verification failed:') else None)
        actual = 'error' if error else r['verdict']
        row = {'id':case['question_id'], 'question':case['question'], 'stratum':case['stratum'],
               'expected':case['expected'], 'actual':actual, 'raw_verdict':r['verdict'],
               'reason':reason, 'error':error, 'extraction_method':extraction.get('extraction_method'),
               'review_priority_score':a['review_priority_score'], 'verification_metrics':a['metrics'],
               'nli_comparisons':sum(len(c.get('evidence',[])) for c in
                   list(r.get('option_reviews',{}).values()) + r.get('explanation_reviews',[]))}
        rows.append(row)
    summary = summarize(rows, QUESTION_LABELS)
    invalid = [r for r in rows if r['expected']=='rejected']
    summary['invalid_explicitly_rejected'] = sum(r['actual']=='rejected' for r in invalid)
    summary['invalid_not_supported_including_errors'] = sum(r['actual']!='supported' for r in invalid)
    summary['extraction_methods'] = dict(Counter(r['extraction_method'] or 'none' for r in rows))
    summary['verification_process_metrics'] = audit['metrics']
    summary['review_priority_score'] = audit['review_priority_score']
    summary['delivery_allowed'] = False
    return {'rows':rows, 'summary':summary}


def self_test():
    rows = [{'expected':'supported','actual':'supported','nli_comparisons':1},
            {'expected':'supported','actual':'contradicted'},
            {'expected':'contradicted','actual':'supported'},
            {'expected':'uncertain','actual':'uncertain'},
            {'expected':'uncertain','actual':'error'}]
    s = summarize(rows, CLAIM_LABELS)
    require(s['matches']==2 and s['exact_match_pct']==40, 'Match counting failed')
    require(s['false_or_invalid_supported']==1 and s['true_or_valid_falsely_rejected_or_contradicted']==1,
            'Adverse decision counting failed')
    require(s['execution_errors']==1 and s['decisive_accuracy_pct']==33.3333, 'Error or decisive counting failed')
    require(s['support_precision_pct']==50 and s['nli_comparisons']==1, 'Precision or work counting failed')
    class Fake:
        def verify_claim(self, claim):
            if claim=='error':
                raise RuntimeError('simulated')
            return {'verdict':'supported','evidence':[{'evidence_id':'F1'}],
                    'supporting_ids':['F1'],'contradicting_ids':[]}
    fake_cases = [{'id':'1','claim':'test','expected':'supported','reference_evidence_ids':['F1a']},
                  {'id':'2','claim':'error','expected':'uncertain','reference_evidence_ids':[]}]
    result = evaluate_claims(Fake(),fake_cases,{'F1a':'F1'})
    require(result['summary']['matches']==1 and result['summary']['reference_evidence_hit_pct']==100,
            'Reference mapping or execution error handling failed')
    print('PASS: metric arithmetic, adverse decisions, error handling, reference mapping')
    class FakeQuestionEngine:
        def validate_assessment(self, draft):
            require(all(set(q)==set(QUESTION_FIELDS) for q in draft['questions']), 'Reference labels leaked')
            return {'delivery_allowed':False,'reviews':[
                {'question_id':q['question_id'],'delivery_allowed':False,'verdict':'uncertain',
                 'extraction':{'error':'simulated failure'},'reason':'Extraction failed'}
                for q in draft['questions']]}
    def fake_audit(draft, result):
        return {'questions':[{'question_id':q['question_id'],'delivery_allowed':False,
                              'review_priority_score':2,'metrics':{}} for q in draft['questions']],
                'metrics':{},'review_priority_score':2}
    case={'question_id':'Q','question':'test question','options':['a','b','c','d'],
          'correct_option':'A','explanation':'test explanation','expected':'uncertain',
          'rationale':'test reference','stratum':'test'}
    result=evaluate_questions(FakeQuestionEngine(),[case],fake_audit)
    require(result['summary']['matches']==0 and result['summary']['execution_errors']==1,
            'Question extraction failure incorrectly counted as correct abstention')
    print('PASS: reference-label isolation and question error accounting')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--claims-only',action='store_true')
    args=p.parse_args()
    data=load_cases()
    self_test()
    print('PASS: benchmark data validation (30 claims, 15 questions)')
    print('Benchmark SHA-256:',sha(DATA),flush=True)
    if args.self_test:
        return
    destination=HERE/('trust_benchmark_claims_results.json' if args.claims_only else 'trust_benchmark_results.json')
    require(not destination.exists(), 'Results already exist; archive that file before rerunning')
    original=ROOT/'knowledge_base'/'python_functions_knowledge.json'
    atomic=ROOT/'knowledge_base'/'python_functions_atomic.json'
    parent_rows=json.loads(original.read_text(encoding='utf-8'))
    atomic_rows=json.loads(atomic.read_text(encoding='utf-8'))
    parent={r['id'] for r in parent_rows}
    mapping={r['id']:r['parent_id'] for r in atomic_rows}
    require(len(parent)==len(parent_rows) and len(mapping)==len(atomic_rows) and set(mapping.values())<=parent,
            'Invalid knowledge base IDs')
    require(all(set(c['reference_evidence_ids'])<=set(mapping) for c in data['claims']), 'Reference IDs missing from KB')
    from trust.nli_engine import NLIEngine
    from trust.evidence_relevance_filter import EvidenceRelevanceFilter
    from trust.hybrid_validator import HybridValidator
    from trust.hybrid_validator_v2 import HybridValidatorV2, DiagnosticExtractionCache
    from trust.claim_extractor import ClaimExtractor
    from trust.reliability_engine import evaluate_assessment
    print('Loading cached models...',flush=True)
    nli=NLIEngine(local_files_only=True)
    rf=EvidenceRelevanceFilter(relative_threshold=.65)
    extractor=object() if args.claims_only else DiagnosticExtractionCache(ClaimExtractor())
    engines={'v1_original':HybridValidator(extractor=extractor,nli=nli,threshold=.85),
             'v2_absolute':HybridValidatorV2(extractor=extractor,nli=nli,relevance_filter=rf,threshold=.85,filtering='absolute'),
             'v2_relative':HybridValidatorV2(extractor=extractor,nli=nli,relevance_filter=rf,threshold=.85,filtering='relative')}
    report={'benchmark_id':data['benchmark_id'],'benchmark_sha256':sha(DATA),
            'original_kb_sha256':sha(original),'atomic_kb_sha256':sha(atomic),
            'configuration':{'nli_threshold':.85,'absolute_threshold':.39,'relative_threshold':.65,
                             'lexical_weight':.5,'top_k':3,'claims_only':args.claims_only},
            'label_policy':data['label_policy'],'results':{},'delivery_allowed':False}
    for name,engine in engines.items():
        print('\nVALIDATOR:',name,flush=True)
        start=time.perf_counter()
        reference_map=mapping if name=='v1_original' else {k:k for k in mapping}
        claims=evaluate_claims(engine,data['claims'],reference_map)
        section={'claims':claims,'claim_elapsed_seconds':round(time.perf_counter()-start,3)}
        for row in claims['rows']:
            print(json.dumps(row,ensure_ascii=True))
        if not args.claims_only:
            questions=evaluate_questions(engine,data['questions'],evaluate_assessment)
            section['questions']=questions
            for row in questions['rows']:
                print(json.dumps(row,ensure_ascii=True))
        report['results'][name]=section
    summary={name:{k:v['summary'] for k,v in section.items() if k in ('claims','questions')}
             for name,section in report['results'].items()}
    print('\nBENCHMARK SUMMARY')
    print(json.dumps(summary,indent=2,ensure_ascii=True,allow_nan=False))
    # Preserve an existing frozen run; do not silently overwrite it.
    with destination.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    print('Results saved:',destination)
    print('Assistant-authored held-out cases only; no calibration or student delivery authorized.')


if __name__=='__main__':
    main()
