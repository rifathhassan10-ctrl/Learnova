"""Learnova human-review-only delivery gate. Run: python -m trust.student_delivery_gate.

Backend must authenticate students/reviewers and implement trusted_approval_lookup
using server-controlled storage. Never construct approval records from student input.
No automatic approval from AI verdicts, scores, or this module's test fixtures.
"""
import hashlib
import hmac
import json
import re
from copy import deepcopy

POLICY_VERSION = 'human_review_only_v1'
CHECKS = ('question_clear', 'exactly_one_correct_option', 'answer_key_correct',
          'explanation_correct_and_complete', 'appropriate_for_student')


def _text(value, name, minimum=1, maximum=600):
    if not isinstance(value, str) or not minimum <= len(value.strip()) <= maximum:
        raise ValueError(f'Invalid {name}')
    return value


def _snapshot(assessment):
    # Copy the exact JSON content once, including metadata. Never mutate the draft.
    if not isinstance(assessment, dict):
        raise ValueError('Assessment must be a dictionary')
    encoded = json.dumps(assessment, sort_keys=True, ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    a = json.loads(encoded)
    for field in ('assessment_id', 'student_id', 'topic'):
        _text(a.get(field), field, maximum=120)
    questions = a.get('questions')
    count = a.get('question_count')
    if (type(count) is not int or not isinstance(questions, list)
            or not 1 <= count <= 5 or len(questions) != count):
        raise ValueError('Invalid question count')
    ids = set()
    for q in questions:
        if not isinstance(q, dict):
            raise ValueError('Invalid question')
        qid = _text(q.get('question_id'), 'question_id', maximum=120)
        if qid in ids:
            raise ValueError('Duplicate question ID')
        ids.add(qid)
        _text(q.get('question'), 'question', minimum=5)
        _text(q.get('explanation'), 'explanation', minimum=5, maximum=500)
        options = q.get('options')
        if not isinstance(options, list) or len(options) != 4:
            raise ValueError('Expected four options')
        normalized = [' '.join(_text(o, 'option').casefold().split()) for o in options]
        if len(set(normalized)) != 4:
            raise ValueError('Duplicate options')
        if q.get('correct_option') not in ('A', 'B', 'C', 'D'):
            raise ValueError('Invalid answer key')
    return a, hashlib.sha256(encoded).hexdigest()


def assessment_digest(assessment):
    """Hash the exact JSON snapshot that a reviewer independently reviews."""
    return _snapshot(assessment)[1]


def _check_approval(record, a, digest):
    if not isinstance(record, dict) or record.get('status') != 'approved':
        raise ValueError('No active human approval')
    if record.get('policy_version') != POLICY_VERSION:
        raise ValueError('Approval policy mismatch')
    if record.get('assessment_id') != a['assessment_id']:
        raise ValueError('Approval assessment mismatch')
    if record.get('student_id') != a['student_id']:
        raise ValueError('Approval student mismatch')
    approved_digest = record.get('assessment_sha256')
    if (not isinstance(approved_digest, str)
            or not re.fullmatch(r'[a-f0-9]{64}', approved_digest)
            or not hmac.compare_digest(approved_digest, digest)):
        raise ValueError('Assessment changed or approval hash invalid')
    _text(record.get('reviewer_id'), 'reviewer_id', maximum=120)
    _text(record.get('approval_id'), 'approval_id', maximum=120)
    reviews = record.get('question_reviews')
    if not isinstance(reviews, list) or len(reviews) != a['question_count']:
        raise ValueError('Incomplete human review')
    reviewed = set()
    for item in reviews:
        if not isinstance(item, dict):
            raise ValueError('Invalid human review')
        qid = _text(item.get('question_id'), 'review question_id', maximum=120)
        if qid in reviewed:
            raise ValueError('Duplicate human review')
        reviewed.add(qid)
        checks = item.get('checks')
        if not isinstance(checks, dict) or any(checks.get(k) is not True for k in CHECKS):
            raise ValueError('Required human checks not complete')
        _text(item.get('review_note'), 'review note', maximum=2000)
    if reviewed != {q['question_id'] for q in a['questions']}:
        raise ValueError('Human review question IDs mismatch')


class StudentDeliveryGate:
    def __init__(self, trusted_approval_lookup):
        """lookup(assessment_id) returns latest active/revoked server-side record or None.

        The backend, not this function, must ensure reviewer authorization, student
        authentication, record integrity, revocation and audit-log persistence.
        """
        if not callable(trusted_approval_lookup):
            raise TypeError('Trusted approval lookup must be callable')
        self._lookup = trusted_approval_lookup

    def release(self, assessment, authenticated_student_id):
        """Return a redacted student payload only for the exact human-approved snapshot.

        authenticated_student_id must come from the server auth context, never the
        request body's claimed identity. Result is a backend decision, not a token.
        """
        def blocked(reason):
            return {'delivery_allowed': False, 'status': 'blocked',
                    'policy_version': POLICY_VERSION, 'reason': reason,
                    'student_payload': None}
        try:
            a, digest = _snapshot(assessment)
            _text(authenticated_student_id, 'authenticated_student_id', maximum=120)
            if a['student_id'] != authenticated_student_id:
                return blocked('Student ownership mismatch')
        except (ValueError, TypeError, OverflowError, RecursionError):
            return blocked('Invalid assessment or student identity')
        try:
            record = self._lookup(a['assessment_id'])
        except Exception:
            return blocked('Trusted approval lookup failed')
        try:
            _check_approval(record, a, digest)
        except ValueError as exc:
            return blocked(str(exc))
        except Exception:
            return blocked('Invalid trusted approval record')
        # Strict allowlist: never include answer keys, explanations, review records,
        # risk scores, validation results or arbitrary draft metadata.
        payload = {'assessment_id': a['assessment_id'], 'topic': a['topic'],
                   'question_count': a['question_count'], 'questions': [
                       {k: q[k] for k in ('question_id', 'question', 'options')}
                       for q in a['questions']]}
        return {'delivery_allowed': True, 'status': 'human_approved',
                'policy_version': POLICY_VERSION, 'reason': 'Exact snapshot has active human approval',
                'student_payload': payload}


def self_test():
    # Synthetic fixtures only. NOT real approvals; never persist or expose as an API.
    a = {'assessment_id': 'gate-test-001', 'student_id': 'S001', 'topic': 'Functions',
         'question_count': 1, 'status': 'draft_unverified', 'questions': [
             {'question_id': 'q1', 'question': 'What does def define?',
              'options': ['A function', 'A loop', 'A class', 'A string'],
              'correct_option': 'A', 'explanation': 'The def statement defines a function.',
              'private_metadata': 'not for students'}]}
    approved = {'policy_version': POLICY_VERSION, 'status': 'approved',
                'approval_id': 'TEST-ONLY', 'reviewer_id': 'SIMULATED-REVIEWER',
                'assessment_id': a['assessment_id'], 'student_id': a['student_id'],
                'assessment_sha256': assessment_digest(a), 'question_reviews': [
                    {'question_id': 'q1', 'checks': {k: True for k in CHECKS},
                     'review_note': 'Synthetic fixture only.'}]}
    tests = 0
    def check(name, condition):
        nonlocal tests
        if not condition:
            raise AssertionError(name)
        tests += 1
        print('PASS:', name)
    def run(draft=a, record=approved, student='S001'):
        return StudentDeliveryGate(lambda _: record).release(draft, student)
    def denied(result):
        return result['delivery_allowed'] is False and result['student_payload'] is None
    result = run()
    check('exact human-approved snapshot released', result['delivery_allowed'] is True)
    check('student payload strict allowlist', set(result['student_payload']) ==
          {'assessment_id', 'topic', 'question_count', 'questions'} and
          set(result['student_payload']['questions'][0]) == {'question_id', 'question', 'options'})
    check('draft not modified', a['questions'][0]['correct_option'] == 'A' and a['status'] == 'draft_unverified')
    check('no approval blocked', denied(run(record=None)))
    check('student ownership enforced', denied(run(student='S002')))
    for field, value in [('status', 'revoked'), ('assessment_id', 'other'),
                         ('student_id', 'S002'), ('policy_version', 'obsolete'),
                         ('reviewer_id', ''), ('assessment_sha256', '0' * 64)]:
        r = deepcopy(approved)
        r[field] = value
        check(f'invalid approval {field} blocked', denied(run(record=r)))
    for field, value in [('question', 'What does class define?'), ('correct_option', 'B'),
                         ('explanation', 'A modified explanation.'), ('options', ['A loop', 'A function', 'A class', 'A string'])]:
        draft = deepcopy(a)
        draft['questions'][0][field] = value
        check(f'changed {field} invalidates approval', denied(run(draft=draft)))
    r = deepcopy(approved)
    r['question_reviews'][0]['checks']['answer_key_correct'] = False
    check('incomplete checks blocked', denied(run(record=r)))
    r = deepcopy(approved)
    r['question_reviews'][0]['question_id'] = 'other'
    check('wrong reviewed question ID blocked', denied(run(record=r)))
    draft = deepcopy(a)
    draft['question_count'] = 2
    check('malformed count blocked', denied(run(draft=draft)))
    draft = deepcopy(a)
    draft['questions'].append(deepcopy(draft['questions'][0]))
    draft['question_count'] = 2
    check('duplicate question IDs blocked', denied(run(draft=draft)))
    draft = deepcopy(a)
    draft['delivery_allowed'] = True
    draft['review_priority_score'] = 0
    draft['human_approval'] = approved
    check('client-supplied approval and scores ignored', denied(run(draft=draft, record=None)))
    def unavailable(_):
        raise RuntimeError('simulated storage error')
    check('storage failure blocks release', denied(StudentDeliveryGate(unavailable).release(a, 'S001')))
    def bad_lookup(_):
        raise ValueError('private database details')
    failure = StudentDeliveryGate(bad_lookup).release(a, 'S001')
    check('lookup errors do not disclose internal details', denied(failure) and
          failure['reason'] == 'Trusted approval lookup failed')
    # Real-time lookup: latest revoked record supersedes prior approval.
    store = {a['assessment_id']: deepcopy(approved)}
    gate = StudentDeliveryGate(store.get)
    before = gate.release(a, 'S001')['delivery_allowed']
    store[a['assessment_id']]['status'] = 'revoked'
    check('revocation respected on next lookup', before and denied(gate.release(a, 'S001')))
    print(f'Self-tests passed: {tests}/{tests} (synthetic approvals, not real student authorization).')
    print('Human-review-only policy. No models loaded and no approval records persisted.')


if __name__ == '__main__':
    self_test()
