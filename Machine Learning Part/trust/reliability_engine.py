"""Learnova verification completeness metrics, NOT factual probabilities.
Run: python -m trust.reliability_engine [--live]
"""
import argparse
import copy
import json
from math import isfinite

from trust.hallucination_risk import score_assessment as risk_assessment

LETTERS = 'ABCD'
COUNT_KEYS = ('required_slots', 'reviewed_slots', 'evidence_slots',
              'decisive_slots', 'aligned_slots', 'opposed_slots', 'conflicting_slots')


def percentage(n, d):
    return round(100 * n / d, 4) if d else None


def metrics(counts):
    d = counts['required_slots']
    return {
        'review_coverage_pct': percentage(counts['reviewed_slots'], d),
        'evidence_coverage_pct': percentage(counts['evidence_slots'], d),
        'decisive_signal_coverage_pct': percentage(counts['decisive_slots'], d),
        'expected_signal_agreement_pct': percentage(counts['aligned_slots'], d),
    }


def inspect_slot(label, expected, extracted_claim, review, threshold):
    """Match the extracted text and check internal NLI evidence consistency."""
    slot = {'slot': label, 'expected_signal': expected,
            'claim': extracted_claim, 'reviewed': False, 'evidence_count': 0,
            'signal': None, 'aligned': False, 'issue': None}

    def invalid(reason):
        slot['issue'] = reason
        return slot

    if not isinstance(extracted_claim, str) or not extracted_claim.strip():
        return invalid('No usable extracted claim')
    if not isinstance(review, dict) or review.get('claim') != extracted_claim:
        return invalid('Missing review or extracted claim mismatch')
    evidence = review.get('evidence')
    if not isinstance(evidence, list):
        return invalid('Missing evidence list')
    if type(threshold) not in (int, float) or not isfinite(threshold) or not 0.5 < threshold <= 1:
        return invalid('Invalid NLI threshold')
    ids, support, contradiction = set(), set(), set()
    for e in evidence:
        if not isinstance(e, dict):
            return invalid('Malformed evidence')
        eid = e.get('evidence_id')
        if not isinstance(eid, str) or not eid.strip() or eid in ids:
            return invalid('Missing or duplicate evidence ID')
        if any(not isinstance(e.get(k), str) or not e[k].strip() for k in ('text', 'source')):
            return invalid('Missing evidence text or source')
        ids.add(eid)
        scores = e.get('scores')
        if not isinstance(scores, dict) or set(scores) != {'entailment', 'contradiction', 'neutral'}:
            return invalid('Missing NLI score fields')
        if any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
            return invalid('Invalid NLI score')
        if abs(sum(scores.values()) - 1) > 1e-4:
            return invalid('NLI scores do not sum to one')
        v = e.get('verdict')
        if not isinstance(v, str) or v not in scores or scores[v] < max(scores.values()) - 1e-7:
            return invalid('Inconsistent NLI label')
        if v == 'entailment' and scores[v] >= threshold:
            support.add(eid)
        if v == 'contradiction' and scores[v] >= threshold:
            contradiction.add(eid)
    for field, expected_ids in [('supporting_ids', support), ('contradicting_ids', contradiction)]:
        refs = review.get(field)
        if (not isinstance(refs, list) or any(not isinstance(x, str) for x in refs)
                or len(refs) != len(set(refs)) or set(refs) != expected_ids):
            return invalid('Inconsistent ' + field)
    signal = ('conflicting' if support and contradiction else 'supported' if support else
              'contradicted' if contradiction else 'uncertain')
    if review.get('verdict') != signal:
        return invalid('Claim verdict inconsistent with evidence')
    slot.update(reviewed=True, evidence_count=len(evidence), signal=signal,
                aligned=signal == expected)
    if not evidence:
        slot['issue'] = 'No evidence compared'
    return slot


def evaluate_question(question, review, risk):
    extraction = review.get('extraction')
    extraction = extraction if isinstance(extraction, dict) else {}
    threshold = review.get('threshold')
    key = question.get('correct_option')
    option_claims = extraction.get('option_claims')
    option_map = {}
    if isinstance(option_claims, list) and all(isinstance(c, dict) for c in option_claims):
        labels = [c.get('option') for c in option_claims]
        if len(labels) == 4 and all(isinstance(x, str) for x in labels) and set(labels) == set(LETTERS):
            option_map = {c['option']: c.get('claim') for c in option_claims}
    options = review.get('option_reviews')
    options = options if isinstance(options, dict) else {}
    slots = [inspect_slot('option_' + k, 'supported' if k == key else 'contradicted',
                          option_map.get(k), options.get(k), threshold) for k in LETTERS]
    claims = extraction.get('explanation_claims')
    known_explanation_slots = (isinstance(claims, list) and bool(claims) and
                               all(isinstance(c, str) and c.strip() for c in claims))
    # If extraction is absent, reserve at least one unresolved explanation slot.
    # This denominator is a lower bound, not proof every original assertion was extracted.
    claims = claims if known_explanation_slots else [None]
    explanation_reviews = review.get('explanation_reviews')
    explanation_reviews = explanation_reviews if isinstance(explanation_reviews, list) else []
    for i, claim in enumerate(claims):
        slots.append(inspect_slot('explanation_' + str(i + 1), 'supported', claim,
                                  explanation_reviews[i] if i < len(explanation_reviews) else None,
                                  threshold))
    counts = dict(required_slots=len(slots),
                  reviewed_slots=sum(s['reviewed'] for s in slots),
                  evidence_slots=sum(s['evidence_count'] > 0 for s in slots),
                  decisive_slots=sum(s['signal'] in ('supported', 'contradicted') for s in slots),
                  aligned_slots=sum(s['aligned'] for s in slots),
                  opposed_slots=sum(s['signal'] in ('supported', 'contradicted') and not s['aligned'] for s in slots),
                  conflicting_slots=sum(s['signal'] == 'conflicting' for s in slots))
    eligible = (isinstance(key, str) and key in LETTERS and bool(option_map) and
                set(options) == set(LETTERS) and known_explanation_slots and
                len(explanation_reviews) == len(claims) and
                extraction.get('missing_context') is False and not extraction.get('error') and
                extraction.get('extraction_method') == 'template' and
                extraction.get('status') == 'extracted_unverified' and
                review.get('verdict') == 'supported' and
                review.get('delivery_allowed') is False and
                risk['review_priority_score'] == 0 and counts['aligned_slots'] == counts['required_slots'])
    return {'question_id': question['question_id'], 'validator_verdict': review.get('verdict'),
            'review_priority_score': risk['review_priority_score'],
            'status': 'expected_signals_complete' if eligible else 'review_required_incomplete_or_adverse_signals',
            'counts': counts, 'metrics': metrics(counts), 'slots': slots,
            'explanation_slot_count_is_lower_bound': not known_explanation_slots,
            'extraction_completeness_independently_verified': False,
            'human_review_required': True, 'delivery_allowed': False}


def evaluate_assessment(assessment, validation):
    """Audit a single validation result; do not rerun LLM or NLI inference."""
    risk = risk_assessment(assessment, validation)  # also validates ID alignment
    reviews = {r['question_id']: r for r in validation['reviews']}
    priorities = {r['question_id']: r for r in risk['questions']}
    results = [evaluate_question(q, reviews[q['question_id']], priorities[q['question_id']])
               for q in assessment['questions']]
    totals = {k: sum(r['counts'][k] for r in results) for k in COUNT_KEYS}
    return {'assessment_id': assessment['assessment_id'],
            'metric_type': 'verification_process_metrics_not_correctness_probability',
            'aggregation': 'pooled_required_slots', 'counts': totals, 'metrics': metrics(totals),
            'questions_with_complete_expected_signals': sum(r['status'] == 'expected_signals_complete' for r in results),
            'question_count': len(results), 'review_priority_score': risk['review_priority_score'],
            'questions': results, 'human_review_required': True, 'delivery_allowed': False,
            'extraction_completeness_independently_verified': False}


def self_test():
    q = {'question_id': '1', 'correct_option': 'A'}
    def claim(text, signal):
        labels = {'supported': ['entailment'], 'contradicted': ['contradiction'],
                  'uncertain': ['neutral'], 'conflicting': ['entailment', 'contradiction']}
        ev = []
        for i, label in enumerate(labels[signal]):
            ev.append({'evidence_id': str(i), 'source': 'test-source', 'text': 'test evidence',
                       'verdict': label, 'scores': {k: .98 if k == label else .01
                          for k in ('entailment', 'contradiction', 'neutral')}})
        return {'claim': text, 'verdict': signal, 'evidence': ev,
                'supporting_ids': [e['evidence_id'] for e in ev if e['verdict'] == 'entailment'],
                'contradicting_ids': [e['evidence_id'] for e in ev if e['verdict'] == 'contradiction']}
    base = {'question_id': '1', 'verdict': 'supported', 'delivery_allowed': False, 'threshold': .85,
            'extraction': {'status': 'extracted_unverified', 'extraction_method': 'template', 'missing_context': False,
                           'option_claims': [{'option': k, 'claim': 'claim ' + k} for k in LETTERS],
                           'explanation_claims': ['explanation']},
            'option_reviews': {k: claim('claim ' + k, 'supported' if k == 'A' else 'contradicted') for k in LETTERS},
            'explanation_reviews': [claim('explanation', 'supported')]}
    a = {'assessment_id': 'test', 'question_count': 1, 'questions': [q]}
    def run(r):
        return evaluate_assessment(a, {'assessment_id': 'test', 'delivery_allowed': False, 'reviews': [r]})['questions'][0]
    cases = [('all expected signals', base, (5, 5, 5, 5), True)]
    for name, signal, expected in [('uncertain key', 'uncertain', (5, 5, 4, 4)),
                                   ('contradicted key', 'contradicted', (5, 5, 5, 4)),
                                   ('conflicting key', 'conflicting', (5, 5, 4, 4))]:
        r = copy.deepcopy(base); r['option_reviews']['A'] = claim('claim A', signal); r['verdict'] = 'uncertain'
        cases.append((name, r, expected, False))
    r = copy.deepcopy(base); r['option_reviews']['A'] = dict(claim('claim A', 'uncertain'), evidence=[])
    cases.append(('no evidence', r, (5, 4, 4, 4), False))
    r = copy.deepcopy(base); r['option_reviews']['A']['claim'] = 'different text'
    cases.append(('claim mismatch', r, (4, 4, 4, 4), False))
    r = copy.deepcopy(base); r['option_reviews']['A']['supporting_ids'] = ['wrong']
    cases.append(('invalid reference', r, (4, 4, 4, 4), False))
    r = copy.deepcopy(base); r['option_reviews']['A']['evidence'][0]['scores']['entailment'] = .5
    cases.append(('invalid scores', r, (4, 4, 4, 4), False))
    r = copy.deepcopy(base); r['extraction']['missing_context'] = True; r['option_reviews'] = {}; r['extraction']['option_claims'] = []
    cases.append(('missing context', r, (1, 1, 1, 1), False))
    r = copy.deepcopy(base); r['extraction']['explanation_claims'].append('unreviewed')
    cases.append(('missing explanation review', r, (5, 5, 5, 5), False))
    r = copy.deepcopy(base); r['extraction']['explanation_claims'] = []; r['explanation_reviews'] = []
    cases.append(('unknown explanation count', r, (4, 4, 4, 4), False))
    for name, review, expected, complete in cases:
        result = run(review); c = result['counts']
        actual = tuple(c[k] for k in ('reviewed_slots', 'evidence_slots', 'decisive_slots', 'aligned_slots'))
        assert actual == expected, (name, actual, expected)
        assert (result['status'] == 'expected_signals_complete') == complete, name
        assert result['delivery_allowed'] is False
        if name == 'unknown explanation count':
            assert result['explanation_slot_count_is_lower_bound'] and c['required_slots'] == 5
        if name == 'missing explanation review':
            assert c['required_slots'] == 6
        print('PASS:', name)
    a2 = dict(a, question_count=2, questions=[q, dict(q, question_id='2')])
    r2 = copy.deepcopy(cases[2][1]); r2['question_id'] = '2'
    v2 = {'assessment_id': 'test', 'delivery_allowed': False, 'reviews': [r2, base]}
    result = evaluate_assessment(a2, v2)
    assert result['counts']['required_slots'] == 10 and result['counts']['aligned_slots'] == 9
    assert result['metrics']['expected_signal_agreement_pct'] == 90 and result['delivery_allowed'] is False
    print('PASS: pooled metrics and ID alignment')
    try:
        evaluate_assessment(a2, dict(v2, reviews=[base, base]))
    except ValueError:
        print('PASS: duplicate review ID rejected')
    else:
        raise AssertionError('Duplicate IDs accepted')
    print('Self-tests passed: 13/13 (simulated signals, not model accuracy).')


def live_test():
    from trust.hybrid_validator_v2 import HybridValidatorV2
    rows = [
        ("What does the 'def' keyword do in Python?", ['Defines a function', 'Defines a class', 'Defines a loop', 'Defines a variable'], 'A', 'def defines a function.'),
        ('Which of the following is not a valid Python function parameter type?', ['Integer', 'String', 'List', 'Dictionary'], 'D', 'Dictionaries cannot be function arguments.'),
        ('What is the result of calling a function without any arguments?', ['An error', 'The function is skipped', "The function's default arguments are used", "The function's return value is undefined"], 'A', 'Calling without arguments always raises TypeError.')]
    draft = {'assessment_id': 'reliability-regression-001', 'topic': 'Functions', 'question_count': len(rows),
             'questions': [dict(question_id=str(i), question=q, options=o, correct_option=k, explanation=e)
                           for i, (q, o, k, e) in enumerate(rows, 1)]}
    print('Loading cached models and running validator (Ollama required)...', flush=True)
    validator = HybridValidatorV2(filtering='relative')
    validation = validator.validate_assessment(draft)
    result = evaluate_assessment(draft, validation)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    print('Live regression only. No calibrated reliability probability or delivery authorization.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    self_test()
    if args.live:
        live_test()
