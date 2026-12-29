"""Local Learnova integration regression. Synthetic approvals only; no persistence.
Save as integration/final_regression.py, run python -m integration.final_regression.
Uses the original S001 development fixtures and trusted local model cache.
"""
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

from integration.ml_service import LearnovaMLService, LocalMasteryLookup
from integration.adaptive_provider import AdaptiveProvider
from assessment.answer_evaluator import _fixture
from trust.student_delivery_gate import assessment_digest

ROOT = Path(__file__).resolve().parents[1]
SID = 'S001'


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = ROOT / 'data/topic_mastery.csv'
    demo = ROOT / 'data/topic_mastery_demo.csv'
    protected = [original, demo, ROOT / 'models/recommendation_model.joblib',
                 *(ROOT / 'data' / name for name in ('content_catalog.csv', 'assessment_scores.csv', 'engagement_logs.csv'))]
    before_hash = {p: fingerprint(p) for p in protected}
    n = 0

    def check(name, condition):
        nonlocal n
        if not condition:
            raise AssertionError(name)
        n += 1
        print('PASS:', name, flush=True)

    def equal(a, b):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-6)

    def result(record):
        if record.get('status') != 'ok':
            raise AssertionError(f'Adaptive operation not successful: {record.get("status")}')
        return record['result']

    def mastery(service, topic):
        return next(r['mastery_level'] for r in service.get_student_profile(SID)['topics'] if r['topic'] == topic)

    def gaps(service):
        return [r['topic'] for r in service.get_knowledge_gaps(SID)['gaps']]

    lookup = LocalMasteryLookup(original)
    # Fresh in-memory copy of this student's actual CSV profile. The only mutations
    # later in this test are to this isolated fixture, never to the CSV or database.
    rows = deepcopy(lookup(SID))
    def fixture_lookup(sid):
        return deepcopy(rows) if sid == SID else []

    a, approval, digest, responses = _fixture()
    assert a['student_id'] == SID and a['topic'] == 'Functions'
    approval_store = {}
    service = LearnovaMLService(mastery_lookup=fixture_lookup,
        adaptive_provider=AdaptiveProvider(fixture_lookup), approval_lookup=approval_store.get)
    check('original profile has ten topics and Functions .505', len(rows) == 10 and equal(mastery(service, 'Functions'), .505))
    check('original gaps match', gaps(service) == ['OOP', 'Functions', 'Algorithms'])
    ready = result(service.get_readiness(SID, 'Algorithms'))
    check('Algorithms initially blocked by Functions', ready['ready'] is False and equal(ready['readiness_score'], .505) and ready['next_prerequisite'] == 'Functions')
    ranks = result(service.get_recommendations(SID, top_k=5))
    check('original hybrid top recommendation', len(ranks) == 5 and ranks[0]['content_id'] == 'C023' and abs(ranks[0]['recommendation_score'] - 63.46218574971232) < .01)
    seq = result(service.get_learning_sequence(SID))
    check('original full-pool sequence', [(r['content_id'], r['learning_stage']) for r in seq] == [('C023','Learn'),('C022','Practice')])
    check('top_k=1 does not truncate sequence', len(result(service.get_recommendations(SID, top_k=1))) == 1 and len(result(service.get_learning_sequence(SID))) == 2)
    check('structured explanation sums to ranking score', equal(sum(ranks[0]['structured_explanation']['ranking_factors'].values()), ranks[0]['recommendation_score']))
    check('unapproved fixture blocked', service.release_assessment(a, SID)['delivery_allowed'] is False)
    approval_store[a['assessment_id']] = deepcopy(approval)
    released = service.release_assessment(a, SID)
    check('synthetic approved fixture releases redacted payload', released['delivery_allowed'] is True and all(set(q) == {'question_id','question','options'} for q in released['student_payload']['questions']))
    check('fixture ownership enforced', service.release_assessment(a, 'S002')['delivery_allowed'] is False)

    def submit(answers, sha=digest):
        return service.submit_assessment(a, SID, answers, delivered_assessment_sha256=sha, submission_id='FINAL-REGRESSION-ONLY')

    graded = submit(responses)
    check('real grading and feedback: 2/3 -> .5535', graded['grade_result']['grade']['score'] == 2 and equal(graded['mastery_preview']['updated_mastery'], .5535))
    check('preview alone never updates mastery', graded['mastery_update_applied'] is False and equal(mastery(service, 'Functions'), .505))
    check('wrong delivered digest blocks grading', submit(responses, '0'*64)['mastery_preview'] is None)
    changed = deepcopy(a)
    changed['questions'][0]['correct_option'] = 'B'
    check('changed snapshot invalidates approval', assessment_digest(changed) != digest and service.release_assessment(changed, SID)['delivery_allowed'] is False)
    # Alternative hypothetical all-correct attempt (not a second real submission).
    perfect = [{'question_id': q['question_id'], 'selected_option': q['correct_option']} for q in a['questions']]
    preview = submit(perfect)['mastery_preview']
    check('alternative 3/3 preview -> .6535', equal(preview['updated_mastery'], .6535))
    approval_store[a['assessment_id']]['status'] = 'revoked'
    check('revocation blocks release and grade', service.release_assessment(a, SID)['delivery_allowed'] is False and submit(responses)['mastery_preview'] is None)
    # Simulate an authorized commit ONLY in the isolated in-memory profile.
    next(r for r in rows if r['topic'] == 'Functions')['mastery_level'] = preview['updated_mastery']
    check('fresh profile reads simulated updated mastery', equal(mastery(service, 'Functions'), .6535) and gaps(service) == ['OOP','Algorithms'])
    ready = result(service.get_readiness(SID, 'Algorithms'))
    check('simulated update unlocks Algorithms', ready['ready'] is True and equal(ready['readiness_score'], .6535))
    updated = result(service.get_recommendations(SID, top_k=5))
    check('fresh adaptive ranking switches away from Functions', bool(updated) and updated[0]['topic'] in ('OOP','Algorithms') and all(r['topic'] != 'Functions' for r in updated))
    demo_lookup = LocalMasteryLookup(demo)
    demo_service = LearnovaMLService(mastery_lookup=demo_lookup, adaptive_provider=AdaptiveProvider(demo_lookup))
    check('existing separate demo snapshot .6085', equal(mastery(demo_service, 'Functions'), .6085) and gaps(demo_service) == ['OOP','Algorithms'])
    ready = result(demo_service.get_readiness(SID, 'Algorithms'))
    check('demo readiness .6085', ready['ready'] is True and equal(ready['readiness_score'], .6085))
    ranks = result(demo_service.get_recommendations(SID))
    check('demo hybrid top recommendation', ranks[0]['content_id'] == 'C034' and abs(ranks[0]['recommendation_score'] - 51.321931810924966) < .01)
    seq = result(demo_service.get_learning_sequence(SID))
    check('demo full-pool sequence', [(r['content_id'], r['learning_stage']) for r in seq] == [('C031','Learn'),('C034','Practice')])
    json.dumps({'recommendations': ranks, 'sequence': seq, 'preview': preview}, allow_nan=False)
    check('all protected CSV and model bytes unchanged', all(fingerprint(p) == h for p,h in before_hash.items()))
    print(f'Final regression passed: {n}/24. Synthetic approvals and in-memory update only.')
    print('No Ollama inference, real approval persistence, or database/mastery CSV writes.')


if __name__ == '__main__':
    main()
