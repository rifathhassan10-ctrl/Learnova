"""Learnova deterministic MCQ evaluation. Run: python -m assessment.answer_evaluator.

Server-only API. The backend must supply the authoritative assessment, authenticated
student, server-recorded delivered snapshot digest and submission ID. It must enforce
one attempt per authorized delivery, persist grade/mastery atomically and prevent
replays. This module neither authenticates users nor persists any state.
"""
import argparse
import hmac
import json
import math
import re
from copy import deepcopy
from trust.student_delivery_gate import StudentDeliveryGate, assessment_digest


class AnswerEvaluator:
    def __init__(self, trusted_approval_lookup):
        self.gate = StudentDeliveryGate(trusted_approval_lookup)

    def evaluate(self, assessment, authenticated_student_id, responses, *,
                 delivered_assessment_sha256, submission_id):
        """Grade a complete MCQ submission; return internal result, not student payload.

        responses: list of {'question_id': str, 'selected_option': 'A'|'B'|'C'|'D'}.
        The digest and submission_id MUST come from a trusted server delivery/attempt
        record, not the request. Use immutable snapshots and transactional server storage.
        """
        def blocked(code):
            return {'status': 'blocked', 'reason_code': code,
                    'grade': None, 'mastery_update_applied': False}

        if not isinstance(submission_id, str) or not 1 <= len(submission_id.strip()) <= 120:
            return blocked('invalid_submission_id')
        if not isinstance(delivered_assessment_sha256, str) or not re.fullmatch(
                r'[a-f0-9]{64}', delivered_assessment_sha256):
            return blocked('missing_or_invalid_delivery_digest')
        try:
            # Freeze the exact JSON input before hashing, gating and grading.
            snapshot = json.loads(json.dumps(assessment, ensure_ascii=False,
                                             allow_nan=False, sort_keys=True))
            digest = assessment_digest(snapshot)
        except (ValueError, TypeError, OverflowError, RecursionError):
            return blocked('invalid_assessment')
        if not hmac.compare_digest(digest, delivered_assessment_sha256):
            return blocked('delivered_snapshot_mismatch')
        authorization = self.gate.release(snapshot, authenticated_student_id)
        if authorization.get('delivery_allowed') is not True:
            return blocked('assessment_not_authorized')
        questions = snapshot['questions']
        expected_ids = {q['question_id'] for q in questions}
        if not isinstance(responses, list) or len(responses) != len(questions):
            return blocked('incomplete_or_excess_responses')
        selected = {}
        for response in responses:
            if not isinstance(response, dict) or set(response) != {'question_id', 'selected_option'}:
                return blocked('invalid_response_shape')
            qid = response['question_id']
            option = response['selected_option']
            if not isinstance(qid, str) or qid not in expected_ids:
                return blocked('unknown_question_id')
            if qid in selected:
                return blocked('duplicate_question_response')
            if not isinstance(option, str) or option not in ('A', 'B', 'C', 'D'):
                return blocked('invalid_selected_option')
            selected[qid] = option
        if set(selected) != expected_ids:
            return blocked('incomplete_responses')
        items = [{'question_id': q['question_id'],
                  'selected_option': selected[q['question_id']],
                  'is_correct': selected[q['question_id']] == q['correct_option']}
                 for q in questions]
        score = sum(item['is_correct'] for item in items)
        maximum = len(questions)
        return {'status': 'graded', 'assessment_id': snapshot['assessment_id'],
                'student_id': snapshot['student_id'], 'topic': snapshot['topic'],
                'submission_id': submission_id, 'assessment_sha256': digest,
                'grade': {'score': score, 'max_score': maximum,
                          'percentage': round(100 * score / maximum, 4),
                          'correct_count': score, 'incorrect_count': maximum - score,
                          'question_results': items},
                'grading_method': 'exact_mcq_key_match',
                'mastery_update_applied': False,
                'requires_transactional_commit': True}


def preview_mastery_update(result, previous_mastery, *, feedback_engine=None):
    """Use existing adaptive feedback engine; do not persist the proposed update.

    Only pass an internal successful grade and server-owned current mastery. Never
    accept either value from a student request. Backend must handle stale mastery,
    concurrent submissions and duplicate commits in one transaction.
    """
    if not isinstance(result, dict) or result.get('status') != 'graded':
        raise ValueError('A successful internal grade is required')
    if (isinstance(previous_mastery, bool) or not isinstance(previous_mastery, (int, float))
            or not math.isfinite(previous_mastery) or not 0 <= previous_mastery <= 1):
        raise ValueError('Invalid previous mastery')
    grade = result.get('grade')
    if not isinstance(grade, dict):
        raise ValueError('Missing grade')
    score, maximum = grade.get('score'), grade.get('max_score')
    if (type(score) is not int or type(maximum) is not int or
            not 1 <= maximum <= 5 or not 0 <= score <= maximum):
        raise ValueError('Invalid grade counts')
    items = grade.get('question_results')
    if (not isinstance(items, list) or len(items) != maximum or
            any(not isinstance(i, dict) or type(i.get('is_correct')) is not bool
                or not isinstance(i.get('question_id'), str) for i in items) or
            len({i['question_id'] for i in items}) != maximum or
            sum(i['is_correct'] for i in items) != score):
        raise ValueError('Inconsistent grade details')
    if feedback_engine is None:
        from feedback.adaptive_feedback import AdaptiveFeedbackEngine
        feedback_engine = AdaptiveFeedbackEngine()
    updated = feedback_engine.update_mastery(previous_mastery, score, maximum)
    if (isinstance(updated, bool) or not isinstance(updated, (int, float)) or
            not math.isfinite(updated) or not 0 <= updated <= 1):
        raise ValueError('Invalid mastery returned by feedback engine')
    return {'status': 'preview_only', 'student_id': result['student_id'],
            'topic': result['topic'], 'submission_id': result['submission_id'],
            'previous_mastery': float(previous_mastery), 'updated_mastery': float(updated),
            'mastery_change': round(updated - previous_mastery, 4),
            'assessment_score_pct': round(100 * score / maximum, 4),
            'mastery_update_applied': False, 'requires_transactional_commit': True}


def _fixture():
    """Synthetic fixtures only. Not real approvals or delivery records."""
    from trust.student_delivery_gate import POLICY_VERSION, CHECKS
    a = {'assessment_id': 'answer-test-001', 'student_id': 'S001', 'topic': 'Functions',
         'question_count': 3, 'status': 'draft_unverified', 'questions': [
             {'question_id': 'q1', 'question': 'What does def define?',
              'options': ['A function', 'A loop', 'A string', 'An integer'],
              'correct_option': 'A', 'explanation': 'The def statement defines a function.'},
             {'question_id': 'q2', 'question': 'What does a bare return return?',
              'options': ['Zero', 'None', 'False', 'An empty string'],
              'correct_option': 'B', 'explanation': 'A bare return returns None.'},
             {'question_id': 'q3', 'question': 'What are values passed in a function call called?',
              'options': ['Loops', 'Classes', 'Arguments', 'Modules'],
              'correct_option': 'C', 'explanation': 'Values supplied in a call are arguments.'}]}
    digest = assessment_digest(a)
    approval = {'policy_version': POLICY_VERSION, 'status': 'approved',
                'approval_id': 'TEST-ONLY', 'reviewer_id': 'SIMULATED-REVIEWER',
                'assessment_id': a['assessment_id'], 'student_id': a['student_id'],
                'assessment_sha256': digest, 'question_reviews': [
                    {'question_id': q['question_id'], 'checks': {k: True for k in CHECKS},
                     'review_note': 'Synthetic fixture only.'} for q in a['questions']]}
    responses = [{'question_id': 'q1', 'selected_option': 'A'},
                 {'question_id': 'q2', 'selected_option': 'B'},
                 {'question_id': 'q3', 'selected_option': 'D'}]
    return a, approval, digest, responses


def self_test():
    a, approval, digest, responses = _fixture()
    before = deepcopy(a)
    tests = 0
    def check(name, condition):
        nonlocal tests
        if not condition:
            raise AssertionError(name)
        tests += 1
        print('PASS:', name)
    def run(draft=a, record=approval, student='S001', answers=responses,
            delivered=digest, sid='submission-test-001'):
        return AnswerEvaluator(lambda _: record).evaluate(
            draft, student, answers, delivered_assessment_sha256=delivered, submission_id=sid)
    def denied(r):
        return r['status'] == 'blocked' and r['grade'] is None and not r['mastery_update_applied']
    def answers_for(options):
        return [{'question_id': f'q{i}', 'selected_option': o} for i, o in enumerate(options, 1)]
    good = run()
    check('two correct answers score 2/3', good['grade']['score'] == 2 and good['grade']['max_score'] == 3 and good['grade']['percentage'] == 66.6667)
    check('all correct', run(answers=answers_for('ABC'))['grade']['score'] == 3)
    check('all incorrect', run(answers=answers_for('BCD'))['grade']['score'] == 0)
    check('response ordering independent', run(answers=list(reversed(responses))) == good)
    check('no answer key or explanation exposed in grade', all(set(i) == {'question_id', 'selected_option', 'is_correct'} for i in good['grade']['question_results']))
    check('assessment unchanged and no persistence', a == before and good['mastery_update_applied'] is False)
    check('no active approval blocked', denied(run(record=None)))
    check('wrong student blocked', denied(run(student='S002')))
    revoked = dict(approval, status='revoked')
    check('revoked approval blocked', denied(run(record=revoked)))
    altered = deepcopy(a)
    altered['questions'][0]['correct_option'] = 'B'
    new_approval = dict(approval, assessment_sha256=assessment_digest(altered))
    check('changed snapshot blocked even with new approval', denied(run(draft=altered, record=new_approval)))
    check('missing delivery digest blocked', denied(run(delivered=None)))
    check('missing submission ID blocked', denied(run(sid='')))
    check('partial responses blocked', denied(run(answers=responses[:2])))
    check('extra responses blocked', denied(run(answers=responses + responses[:1])))
    check('duplicate response blocked', denied(run(answers=[responses[0], responses[0], responses[2]])))
    check('unknown question blocked', denied(run(answers=[dict(responses[0], question_id='other'), *responses[1:]])))
    check('invalid option blocked', denied(run(answers=answers_for('AXC'))))
    check('client supplied correctness rejected', denied(run(answers=[dict(responses[0], is_correct=True), *responses[1:]])))
    def broken_lookup(_):
        raise RuntimeError('simulated storage failure')
    check('approval storage failure blocks grading', denied(AnswerEvaluator(broken_lookup).evaluate(a, 'S001', responses, delivered_assessment_sha256=digest, submission_id='test')))
    class SimulatedFeedback:
        def update_mastery(self, old, score, maximum):
            return round(.7 * old + .3 * score / maximum, 4)
    preview = preview_mastery_update(good, .505, feedback_engine=SimulatedFeedback())
    check('mastery preview uses grade counts', preview['updated_mastery'] == .5535 and preview['mastery_change'] == .0485 and not preview['mastery_update_applied'])
    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    check('blocked grade cannot update mastery', raises(lambda: preview_mastery_update(run(record=None), .505, feedback_engine=SimulatedFeedback())))
    check('invalid mastery rejected', raises(lambda: preview_mastery_update(good, float('nan'), feedback_engine=SimulatedFeedback())))
    bad = deepcopy(good)
    bad['grade']['score'] = 3
    check('inconsistent grade rejected', raises(lambda: preview_mastery_update(bad, .505, feedback_engine=SimulatedFeedback())))
    print(f'Self-tests passed: {tests}/{tests} (synthetic fixtures, no persistence).')
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback', action='store_true', help='Test real existing adaptive feedback engine with synthetic grade')
    args = parser.parse_args()
    grade = self_test()
    if args.feedback:
        preview = preview_mastery_update(grade, .505)
        print(json.dumps({'grade_result': grade, 'mastery_preview': preview}, indent=2))
        assert preview['updated_mastery'] == .5535, 'Unexpected mastery; inspect existing feedback engine configuration'
        print('PASS: existing adaptive feedback integration')
    print('No real student authorization, model inference or mastery writes performed.')


if __name__ == '__main__':
    main()
