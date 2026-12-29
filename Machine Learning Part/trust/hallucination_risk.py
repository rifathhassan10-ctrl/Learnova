"""Learnova review-priority signals, not hallucination probabilities.
Run: python -m trust.hallucination_risk [--live]
"""
import argparse
import copy
import json


LEVELS = {0: 'routine_review', 1: 'elevated', 2: 'high', 3: 'critical'}
VALID_CLAIM_VERDICTS = {'supported', 'contradicted', 'uncertain', 'conflicting'}
LETTERS = set('ABCD')


def score_question(question, review):
    """Summarize existing validator signals. Never authorize delivery."""
    flags = []

    def flag(code, severity, detail):
        flags.append({'code': code, 'severity': severity, 'detail': detail})

    def finish():
        priority = max((f['severity'] for f in flags), default=0)
        return {'question_id': question.get('question_id') if isinstance(question, dict) else None,
                'review_priority_score': priority, 'review_priority_level': LEVELS[priority],
                'score_type': 'ordinal_heuristic_not_probability',
                'validator_verdict': review.get('verdict') if isinstance(review, dict) else None,
                'flags': flags, 'human_review_required': True, 'delivery_allowed': False}

    if not isinstance(question, dict) or not isinstance(review, dict):
        flag('invalid_input', 2, 'Expected question and review objects')
        return finish()
    key = question.get('correct_option')
    if not isinstance(key, str) or key not in LETTERS or not question.get('question_id') or question.get('question_id') != review.get('question_id'):
        flag('invalid_question_or_id', 2, 'Invalid key or question-review ID mismatch')
        return finish()
    if review.get('delivery_allowed') is not False:
        flag('unexpected_delivery_state', 2, 'Validator did not explicitly block delivery')
    verdict = review.get('verdict')
    if verdict not in ('supported', 'rejected', 'uncertain'):
        flag('invalid_verdict', 2, 'Missing or unexpected validator verdict')
    elif verdict == 'rejected':
        flag('validator_rejected', 2, str(review.get('reason', 'No reason supplied')))
    elif verdict == 'uncertain':
        flag('validator_uncertain', 1, str(review.get('reason', 'No reason supplied')))

    extraction = review.get('extraction')
    if not isinstance(extraction, dict):
        flag('extraction_missing', 2, 'No usable claim extraction record')
        extraction = {}
    if extraction.get('error'):
        flag('extraction_error', 2, str(extraction['error']))
    if extraction.get('missing_context') is True:
        flag('missing_context', 2, str(extraction.get('context_reason') or 'Required context missing'))
    elif extraction.get('missing_context') is not False:
        flag('context_not_established', 1, 'Context adequacy not established')
    if extraction.get('extraction_method') != 'template' or extraction.get('status') != 'extracted_unverified':
        flag('extraction_not_verified', 1, 'Extraction outside eligible template path')
    if review.get('terminology_warning'):
        flag('terminology_warning', 1, str(review['terminology_warning']))

    def inspect_claim(item, label):
        if not isinstance(item, dict) or not isinstance(item.get('verdict'), str) or item['verdict'] not in VALID_CLAIM_VERDICTS:
            flag('claim_review_missing', 2, label)
            return None
        v = item['verdict']
        evidence = item.get('evidence')
        if not isinstance(evidence, list) or any(not isinstance(e, dict) or not isinstance(e.get('evidence_id'), str) for e in evidence):
            flag('invalid_evidence_record', 2, label)
            return None
        ids = {e['evidence_id'] for e in evidence}
        support = item.get('supporting_ids')
        contradict = item.get('contradicting_ids')
        if (not isinstance(support, list) or not isinstance(contradict, list)
                or any(not isinstance(x, str) or x not in ids for x in support + contradict)):
            flag('invalid_evidence_references', 2, label)
            return None
        derived = ('conflicting' if support and contradict else 'supported' if support else
                   'contradicted' if contradict else 'uncertain')
        if v != derived:
            flag('inconsistent_claim_verdict', 2, label)
            return None
        if not evidence:
            flag('no_evidence_compared', 1, label)
        if v == 'conflicting':
            flag('conflicting_evidence', 2, label)
        if v == 'uncertain':
            flag('unresolved_claim', 1, label)
        return v

    options = review.get('option_reviews')
    if not isinstance(options, dict) or set(options) != LETTERS:
        flag('incomplete_option_reviews', 1, 'All four option reviews are required')
        options = options if isinstance(options, dict) else {}
    option_verdicts = {}
    for letter in 'ABCD':
        if letter not in options:
            continue
        v = inspect_claim(options[letter], 'Option ' + letter)
        option_verdicts[letter] = v
        # A false distractor is desirable, not a hallucination signal.
        if letter == key and v == 'contradicted':
            flag('answer_key_contradiction_signal', 3, 'NLI contradicts selected answer ' + letter)
        elif letter != key and v == 'supported':
            flag('distractor_support_signal', 2, 'NLI supports non-key option ' + letter)
    if option_verdicts.get(key) != 'supported':
        flag('key_not_supported', 1, 'Selected answer lacks unconflicted support')

    explanation_reviews = review.get('explanation_reviews')
    claims = extraction.get('explanation_claims')
    if not isinstance(explanation_reviews, list) or not explanation_reviews:
        flag('explanation_not_reviewed', 1, 'No explanation reviews available')
        explanation_reviews = []
    if (not isinstance(claims, list) or not claims or
            [r.get('claim') if isinstance(r, dict) else None for r in explanation_reviews] != claims):
        flag('explanation_coverage_incomplete', 2, 'Extracted explanation claims and reviews do not align')
    for i, item in enumerate(explanation_reviews, 1):
        v = inspect_claim(item, f'Explanation claim {i}')
        if v == 'contradicted':
            flag('explanation_contradiction_signal', 3, f'NLI contradicts explanation claim {i}')
    return finish()


def score_assessment(assessment, validation):
    """Match question IDs; use worst question priority, not an average."""
    questions = assessment['questions']
    reviews = validation['reviews']
    ids = [q['question_id'] for q in questions]
    review_ids = [r['question_id'] for r in reviews]
    if (not ids or len(ids) != assessment['question_count'] or len(ids) != len(set(ids))
            or len(review_ids) != len(set(review_ids)) or set(ids) != set(review_ids)
            or assessment['assessment_id'] != validation['assessment_id']):
        raise ValueError('Assessment and validation do not align')
    by_id = {r['question_id']: r for r in reviews}
    results = [score_question(q, by_id[q['question_id']]) for q in questions]
    priority = max(r['review_priority_score'] for r in results)
    if validation.get('delivery_allowed') is not False:
        priority = max(priority, 2)
    return {'assessment_id': assessment['assessment_id'], 'review_priority_score': priority,
            'review_priority_level': LEVELS[priority], 'score_type': 'ordinal_heuristic_not_probability',
            'unexpected_validation_delivery_state': validation.get('delivery_allowed') is not False,
            'questions': results, 'human_review_required': True, 'delivery_allowed': False}


def self_test():
    def claim(v, text='example claim'):
        return {'claim': text, 'verdict': v, 'evidence': [{'evidence_id': 'test'}],
                'supporting_ids': ['test'] if v in ('supported', 'conflicting') else [],
                'contradicting_ids': ['test'] if v in ('contradicted', 'conflicting') else []}
    q = {'question_id': '1', 'correct_option': 'A'}
    base = {'question_id': '1', 'verdict': 'supported', 'delivery_allowed': False,
            'extraction': {'missing_context': False, 'extraction_method': 'template',
                           'status': 'extracted_unverified', 'explanation_claims': ['example claim']},
            'option_reviews': {k: claim('supported' if k == 'A' else 'contradicted') for k in 'ABCD'},
            'explanation_reviews': [claim('supported')]}
    cases = [('supported with false distractors', base, 0)]
    for name, field, value, expected in [
        ('uncertain key', 'A', 'uncertain', 1),
        ('contradicted key', 'A', 'contradicted', 3),
        ('supported distractor', 'B', 'supported', 2),
        ('conflicting key', 'A', 'conflicting', 2),
    ]:
        r = copy.deepcopy(base)
        r['option_reviews'][field] = claim(value)
        r['verdict'] = 'uncertain'
        cases.append((name, r, expected))
    r = copy.deepcopy(base); r['explanation_reviews'] = [claim('contradicted')]
    cases.append(('contradicted explanation', r, 3))
    r = copy.deepcopy(base); r['extraction']['missing_context'] = True
    r['verdict'] = 'rejected'; r['option_reviews'] = {}
    cases.append(('missing context', r, 2))
    r = copy.deepcopy(base); r['extraction']['error'] = 'test error'
    cases.append(('extraction failure', r, 2))
    r = copy.deepcopy(base); r['explanation_reviews'] = []
    cases.append(('missing explanation coverage', r, 2))
    r = copy.deepcopy(base); r['option_reviews']['A']['supporting_ids'] = ['unknown']
    cases.append(('invalid evidence reference', r, 2))
    for name, review, expected in cases:
        result = score_question(q, review)
        assert result['review_priority_score'] == expected, (name, result)
        assert result['delivery_allowed'] is False
        print(f'PASS: {name} -> {expected}')
    a = {'assessment_id': 'test', 'question_count': 2, 'questions': [q, dict(q, question_id='2')]}
    validation = {'assessment_id': 'test', 'delivery_allowed': False,
                  'reviews': [base, dict(cases[2][1], question_id='2')]}
    result = score_assessment(a, validation)
    assert result['review_priority_score'] == 3 and result['delivery_allowed'] is False
    print('PASS: assessment uses worst question priority')
    try:
        score_assessment(a, dict(validation, reviews=[base, base]))
    except ValueError:
        print('PASS: duplicate review ID rejected')
    else:
        raise AssertionError('Duplicate review ID accepted')
    print('Self-tests passed: 12/12 (simulated signals, not model accuracy).')


def live_test():
    from trust.hybrid_validator_v2 import HybridValidatorV2
    rows = [
        ("What does the 'def' keyword do in Python?", ['Defines a function', 'Defines a class', 'Defines a loop', 'Defines a variable'], 'A', 'def defines a function.'),
        ('Which of the following is not a valid Python function parameter type?', ['Integer', 'String', 'List', 'Dictionary'], 'D', 'Dictionaries cannot be function arguments.'),
        ('What is the result of calling a function without any arguments?', ['An error', 'The function is skipped', "The function's default arguments are used", "The function's return value is undefined"], 'A', 'Calling without arguments always raises TypeError.')]
    draft = {'assessment_id': 'risk-regression-001', 'topic': 'Functions', 'question_count': len(rows),
             'questions': [dict(question_id=str(i), question=q, options=o, correct_option=k, explanation=e)
                           for i, (q, o, k, e) in enumerate(rows, 1)]}
    print('Loading cached models and running validator (Ollama required)...', flush=True)
    validator = HybridValidatorV2(filtering='relative')
    result = score_assessment(draft, validator.validate_assessment(draft))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print('Live regression only. No calibrated hallucination probability or delivery authorization.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Also run integrated V2 regression')
    args = parser.parse_args()
    self_test()
    if args.live:
        live_test()
