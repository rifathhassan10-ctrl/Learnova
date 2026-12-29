"""Learnova server-side ML facade. Run: python -m integration.ml_service [--profile-only | --adaptive-only | --live].

This is not an HTTP API or authorization layer. Only trusted backend code may
invoke it. Never accept approval records, mastery values, assessment snapshots,
review results, or delivery digests from an untrusted client. The backend owns
identity, roles, storage, transaction isolation, attempt uniqueness and auditing.
No automatic approvals, mastery persistence, or student-facing tutor answers.
"""
import argparse
import csv
import json
from pathlib import Path
from threading import RLock

from tutor.ai_tutor import learning_strategy, mastery_value, topic_name, text_field
from trust.student_delivery_gate import StudentDeliveryGate, assessment_digest
from assessment.answer_evaluator import AnswerEvaluator, preview_mastery_update
from trust.hallucination_risk import score_assessment
from trust.reliability_engine import evaluate_assessment

ROOT = Path(__file__).resolve().parents[1]
MASTERY_PATH = ROOT / 'data' / 'topic_mastery.csv'


def json_copy(value):
    """Reject non-JSON data and non-finite numbers, and detach mutable records."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


class LocalMasteryLookup:
    """Read-only CSV adapter for local demonstrations; NOT a production database."""
    def __init__(self, path=MASTERY_PATH):
        self.path = Path(path)

    def __call__(self, student_id):
        student_id = text_field(student_id, 'student_id')
        rows = []
        with self.path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if (not {'student_id', 'topic_id', 'mastery_level'} <= set(headers)
                    or len(headers) != len(set(headers))):
                raise ValueError('Invalid mastery CSV schema')
            for row in reader:
                if row.get('student_id') == student_id:
                    rows.append({'student_id': student_id,
                                 'topic': topic_name(row['topic_id']),
                                 'mastery_level': mastery_value(float(row['mastery_level']))})
        return rows


class LearnovaMLService:
    """One instance per backend worker. Calls performing ML are serialized per instance.

    mastery_lookup(student_id) -> list of server-owned {student_id, topic, mastery_level}.
    approval_lookup(assessment_id) -> authoritative active/revoked human approval or None.
    adaptive_provider: optional trusted adapter with methods get_readiness(student_id, topic),
      get_recommendations(student_id, top_k), get_learning_sequence(student_id).
      Adapter methods must read fresh authoritative mastery and return JSON-safe data.
    Injected AI components are intended for testing or trusted backend configuration.
    """
    def __init__(self, *, mastery_lookup, approval_lookup=None, adaptive_provider=None,
                 generator=None, validator=None, tutor=None, feedback_engine=None):
        if not callable(mastery_lookup):
            raise TypeError('Trusted mastery lookup required')
        if approval_lookup is not None and not callable(approval_lookup):
            raise TypeError('Invalid approval lookup')
        self._mastery_lookup = mastery_lookup
        self._adaptive = adaptive_provider
        self._generator = generator
        self._validator = validator
        self._tutor = tutor
        self._feedback = feedback_engine
        self._client = self._filter = self._nli = None
        self._lock = RLock()
        # A missing approval store defaults to deny, never simulated approval.
        lookup = approval_lookup if approval_lookup is not None else lambda _: None
        self._gate = StudentDeliveryGate(lookup)
        self._grader = AnswerEvaluator(lookup)

    def _profile(self, student_id):
        sid = text_field(student_id, 'student_id')
        if sid != student_id:
            raise ValueError('Invalid authenticated student ID')
        rows = self._mastery_lookup(sid)
        if not isinstance(rows, list) or not rows:
            raise ValueError('No student mastery records')
        result, seen = [], set()
        for row in rows:
            if not isinstance(row, dict) or row.get('student_id') != sid:
                raise ValueError('Mastery ownership mismatch')
            topic = topic_name(row.get('topic'))
            if topic.casefold() in seen:
                raise ValueError('Duplicate mastery topic')
            seen.add(topic.casefold())
            m = mastery_value(row.get('mastery_level'))
            strategy = learning_strategy(m)
            result.append({'student_id': sid, 'topic': topic, 'mastery_level': m,
                           'knowledge_gap': strategy['knowledge_gap'],
                           'recommended_difficulty': strategy['recommended_difficulty'],
                           'approach': strategy['approach']})
        return result

    def _topic_profile(self, sid, topic):
        canonical = topic_name(topic)
        matches = [r for r in self._profile(sid) if r['topic'].casefold() == canonical.casefold()]
        if len(matches) != 1:
            raise ValueError('No mastery record for topic')
        return matches[0]

    def get_student_profile(self, authenticated_student_id):
        rows = self._profile(authenticated_student_id)
        return {'student_id': authenticated_student_id, 'topics': rows, 'gap_threshold': .60}

    def get_knowledge_gaps(self, authenticated_student_id):
        rows = self._profile(authenticated_student_id)
        return {'student_id': authenticated_student_id, 'gap_threshold': .60,
                'gaps': sorted((r for r in rows if r['knowledge_gap']),
                               key=lambda r: (r['mastery_level'], r['topic']))}

    def _adaptive_call(self, name, sid, *args):
        self._profile(sid)  # verify existence/ownership before invoking the provider
        with self._lock:
            operation = getattr(self._adaptive, name, None)
            if not callable(operation):
                return {'status': 'adapter_not_configured', 'operation': name}
            return {'status': 'ok', 'result': json_copy(operation(sid, *args))}

    def get_readiness(self, authenticated_student_id, topic):
        profile = self._topic_profile(authenticated_student_id, topic)
        return self._adaptive_call('get_readiness', authenticated_student_id, profile['topic'])

    def get_recommendations(self, authenticated_student_id, top_k=5):
        if type(top_k) is not int or not 1 <= top_k <= 50:
            raise ValueError('top_k must be an integer from 1 to 50')
        return self._adaptive_call('get_recommendations', authenticated_student_id, top_k)

    def get_learning_sequence(self, authenticated_student_id):
        return self._adaptive_call('get_learning_sequence', authenticated_student_id)

    def _ensure_shared_models(self):
        # Caller holds _lock. Cache each successfully initialized component.
        if self._client is None:
            from llm.llm_client import LLMClient
            self._client = LLMClient()
        if self._filter is None:
            from trust.evidence_relevance_filter import EvidenceRelevanceFilter
            self._filter = EvidenceRelevanceFilter()
        if self._nli is None:
            from trust.nli_engine import NLIEngine
            self._nli = NLIEngine(local_files_only=True)

    def _get_validator(self):
        if self._validator is None:
            self._ensure_shared_models()
            from trust.claim_extractor import ClaimExtractor
            from trust.hybrid_validator_v2 import HybridValidatorV2
            self._validator = HybridValidatorV2(extractor=ClaimExtractor(client=self._client),
                nli=self._nli, relevance_filter=self._filter, filtering='relative')
        return self._validator

    def _get_tutor(self):
        if self._tutor is None:
            self._ensure_shared_models()
            from rag.rag_pipeline import RAGPipeline
            from tutor.ai_tutor import PersonalizedTutor
            self._tutor = PersonalizedTutor(rag=RAGPipeline(relevance_filter=self._filter,
                client=self._client, nli=self._nli, filtering='relative'))
        return self._tutor

    def generate_assessment_draft(self, authenticated_student_id, topic, count=3, subtopic=None):
        """Reviewer-only. Restrict generation to the current verification domain."""
        profile = self._topic_profile(authenticated_student_id, topic)
        if profile['topic'] != 'Functions':
            raise ValueError('Assessment verification currently covers Functions only')
        if type(count) is not int or not 1 <= count <= 5:
            raise ValueError('count must be an integer from 1 to 5')
        if subtopic is not None:
            subtopic = text_field(subtopic, 'subtopic')
        with self._lock:
            if self._generator is None:
                from assessment.assessment_generator import AssessmentGenerator
                self._generator = AssessmentGenerator()
            draft = json_copy(self._generator.generate_assessment(authenticated_student_id,
                profile['topic'], profile['mastery_level'], count=count, subtopic=subtopic))
            digest = assessment_digest(draft)
            if (draft['student_id'] != authenticated_student_id or draft['topic'] != profile['topic']
                    or draft['question_count'] != count):
                raise ValueError('Generated assessment does not match request')
            return {'status': 'draft_unverified', 'assessment': draft, 'assessment_sha256': digest,
                    'human_review_required': True, 'delivery_allowed': False}

    def review_assessment(self, assessment):
        """Reviewer-only, takes authoritative draft; never creates approval records."""
        snapshot = json_copy(assessment)
        digest = assessment_digest(snapshot)
        with self._lock:
            validation = json_copy(self._get_validator().validate_assessment(json_copy(snapshot)))
            if (validation.get('delivery_allowed') is not False or
                    any(r.get('delivery_allowed') is not False for r in validation['reviews'])):
                raise ValueError('Unexpected validator delivery state')
            risk = score_assessment(snapshot, validation)
            reliability = evaluate_assessment(snapshot, validation)
            return json_copy({'status': 'human_review_required', 'assessment_sha256': digest,
                              'assessment_id': snapshot['assessment_id'], 'validation': validation,
                              'hallucination_risk': risk, 'reliability': reliability,
                              'human_review_required': True, 'delivery_allowed': False})

    def release_assessment(self, assessment, authenticated_student_id):
        """Internal gate decision; send ONLY student_payload after server commit."""
        return json_copy(self._gate.release(assessment, authenticated_student_id))

    def submit_assessment(self, assessment, authenticated_student_id, responses, *,
                          delivered_assessment_sha256, submission_id):
        """Server-only grade + preview. No persistence or replay protection here.

        Pass authoritative delivered snapshot/digest and attempt ID from backend.
        Call inside backend transaction or equivalent optimistic concurrency protocol.
        """
        with self._lock:
            grade = self._grader.evaluate(assessment, authenticated_student_id, responses,
                delivered_assessment_sha256=delivered_assessment_sha256, submission_id=submission_id)
            preview = None
            if grade['status'] == 'graded':
                profile = self._topic_profile(authenticated_student_id, grade['topic'])
                if self._feedback is None:
                    from feedback.adaptive_feedback import AdaptiveFeedbackEngine
                    self._feedback = AdaptiveFeedbackEngine()
                preview = preview_mastery_update(grade, profile['mastery_level'], feedback_engine=self._feedback)
            return json_copy({'grade_result': grade, 'mastery_preview': preview,
                              'mastery_update_applied': False,
                              'requires_transactional_commit': grade['status'] == 'graded'})

    def tutor_review(self, authenticated_student_id, topic, query):
        """Reviewer-only response; do not expose this method to students directly."""
        profile = self._topic_profile(authenticated_student_id, topic)
        query = text_field(query, 'query', 600)
        if profile['topic'] != 'Functions':
            return {'status': 'unsupported_topic', 'human_review_required': True,
                    'delivery_allowed': False, 'mastery_update_applied': False}
        with self._lock:
            result = json_copy(self._get_tutor().respond(query, profile, authenticated_student_id))
            if result.get('delivery_allowed') is not False or result.get('human_review_required') is not True:
                raise ValueError('Unexpected tutor delivery state')
            return result


def self_test():
    from assessment.answer_evaluator import _fixture
    from copy import deepcopy
    from tempfile import TemporaryDirectory
    a, approval, digest, responses = _fixture()
    store = {'approval': None, 'mastery': .505}
    calls = {'review': 0, 'generation': 0, 'tutor': 0}
    def lookup(sid):
        return [{'student_id': 'S001', 'topic': 'Functions', 'mastery_level': store['mastery']},
                {'student_id': 'S001', 'topic': 'Loops', 'mastery_level': .645}] if sid == 'S001' else []
    class Generator:
        def generate_assessment(self, sid, topic, mastery, count=3, subtopic=None):
            calls['generation'] += 1
            assert (sid, topic, mastery, count) == ('S001', 'Functions', .505, 3)
            return deepcopy(a)
    class Validator:
        def validate_assessment(self, assessment):
            calls['review'] += 1
            return {'assessment_id': assessment['assessment_id'], 'delivery_allowed': False,
                    'reviews': [{'question_id': q['question_id'], 'verdict': 'uncertain',
                                 'delivery_allowed': False, 'threshold': .85}
                                for q in assessment['questions']]}
    class Tutor:
        def respond(self, query, profile, sid):
            calls['tutor'] += 1
            return {'status': 'draft_ready_for_review', 'delivery_allowed': False,
                    'human_review_required': True, 'mastery': profile['mastery_level']}
    class Feedback:
        def update_mastery(self, old, score, maximum):
            return round(.7 * old + .3 * score / maximum, 4)
    class Adaptive:
        def get_readiness(self, sid, topic): return {'topic': topic}
        def get_recommendations(self, sid, top_k): return [{'id': 'SIMULATED'}][:top_k]
        def get_learning_sequence(self, sid): return []
    s = LearnovaMLService(mastery_lookup=lookup, approval_lookup=lambda _: store['approval'],
                          generator=Generator(), validator=Validator(), tutor=Tutor(), feedback_engine=Feedback())
    n = 0
    def check(name, condition):
        nonlocal n
        if not condition: raise AssertionError(name)
        n += 1
        print('PASS:', name)
    def raises(fn):
        try: fn()
        except (ValueError, TypeError): return True
        return False
    check('profile reads two topics', len(s.get_student_profile('S001')['topics']) == 2)
    check('gap threshold', [r['topic'] for r in s.get_knowledge_gaps('S001')['gaps']] == ['Functions'])
    check('unknown student blocked', raises(lambda: s.get_student_profile('unknown')))
    bad = LearnovaMLService(mastery_lookup=lambda _: lookup('S001'))
    check('profile ownership mismatch blocked', raises(lambda: bad.get_student_profile('S002')))
    check('missing adaptive adapter explicit', s.get_recommendations('S001')['status'] == 'adapter_not_configured')
    check('top_k validation', raises(lambda: s.get_recommendations('S001', True)))
    x = LearnovaMLService(mastery_lookup=lookup, adaptive_provider=Adaptive())
    check('adaptive adapter contract', x.get_readiness('S001', 'Functions')['result']['topic'] == 'Functions'
          and x.get_recommendations('S001')['result'][0]['id'] == 'SIMULATED'
          and x.get_learning_sequence('S001')['result'] == [])
    draft = s.generate_assessment_draft('S001', 'Functions')
    check('generated snapshot digest and draft only', draft['assessment_sha256'] == digest
          and draft['delivery_allowed'] is False and calls['generation'] == 1)
    check('generation scope', raises(lambda: s.generate_assessment_draft('S001', 'Loops')))
    review = s.review_assessment(a)
    check('single validation shared by actual risk and reliability', calls['review'] == 1 and
          review['hallucination_risk']['assessment_id'] == a['assessment_id'] and
          review['reliability']['counts']['required_slots'] == 15 and review['delivery_allowed'] is False)
    check('unapproved release blocked', s.release_assessment(a, 'S001')['delivery_allowed'] is False)
    store['approval'] = approval
    released = s.release_assessment(a, 'S001')
    check('real gate allowlist', released['delivery_allowed'] is True and
          set(released['student_payload']['questions'][0]) == {'question_id', 'question', 'options'})
    check('student ownership gate', s.release_assessment(a, 'S002')['delivery_allowed'] is False)
    def submit(sha=digest):
        return s.submit_assessment(a, 'S001', responses, delivered_assessment_sha256=sha,
                                   submission_id='SIMULATED-ONLY')
    graded = submit()
    check('real grader and mastery preview', graded['grade_result']['grade']['score'] == 2 and
          graded['mastery_preview']['updated_mastery'] == .5535 and store['mastery'] == .505 and
          graded['mastery_update_applied'] is False)
    check('wrong delivered digest blocked', submit('0'*64)['mastery_preview'] is None)
    store['approval'] = {**approval, 'status': 'revoked'}
    check('revocation blocks grading and delivery', submit()['mastery_preview'] is None and
          s.release_assessment(a, 'S001')['delivery_allowed'] is False)
    check('tutor reviewer-only', s.tutor_review('S001', 'Functions', 'What does def do?')['delivery_allowed'] is False)
    check('unsupported tutor topic skips inference', s.tutor_review('S001', 'Loops', 'What is a loop?')['status'] ==
          'unsupported_topic' and calls['tutor'] == 1)
    store['mastery'] = .6085
    check('fresh mastery profile', s.get_knowledge_gaps('S001')['gaps'] == [] and
          s.tutor_review('S001', 'Functions', 'What does def do?')['mastery'] == .6085)
    check('non-finite JSON rejected', raises(lambda: json_copy({'x': float('nan')})))
    with TemporaryDirectory() as td:
        path = Path(td) / 'mastery.csv'
        path.write_text('student_id,topic_id,mastery_level,last_updated\nS001,Functions,0.505,2026-09-22\n', encoding='utf-8-sig')
        original = path.read_bytes()
        local = LearnovaMLService(mastery_lookup=LocalMasteryLookup(path))
        check('actual CSV schema read-only', local.get_student_profile('S001')['topics'][0]['mastery_level'] == .505
              and path.read_bytes() == original)
        path.write_text('student_id,topic_id,mastery_level\nS001,Functions,0.505\nS001,Functions,0.505\n')
        check('duplicate mastery topic blocked', raises(lambda: local.get_student_profile('S001')))
    print(f'Self-tests passed: {n}/{n} (real gate/grader/risk/reliability; simulated AI and feedback).')
    print('No model inference, approval persistence or mastery writes performed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--profile-only', action='store_true')
    modes.add_argument('--live', action='store_true')
    modes.add_argument('--adaptive-only', action='store_true')
    parser.add_argument('--ranking', choices=['hybrid', 'optimized'], default='hybrid')
    parser.add_argument('--mastery-path', type=Path, default=MASTERY_PATH)
    parser.add_argument('--student-id', default='S001')
    args = parser.parse_args()
    self_test()
    if not (args.profile_only or args.live or args.adaptive_only): return
    from integration.adaptive_provider import AdaptiveProvider, AdaptiveConfigurationError
    lookup = LocalMasteryLookup(args.mastery_path)
    provider = AdaptiveProvider(lookup, ranking=args.ranking)
    service = LearnovaMLService(mastery_lookup=lookup, adaptive_provider=provider)
    def show(label, data):
        print(label, flush=True)
        print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    show('PROFILE', service.get_student_profile(args.student_id))
    show('GAPS', service.get_knowledge_gaps(args.student_id))
    topics = service.get_student_profile(args.student_id)['topics']
    readiness_topic = 'Algorithms' if any(r['topic'] == 'Algorithms' for r in topics) else topics[0]['topic']
    show('READINESS: ' + readiness_topic, service.get_readiness(args.student_id, readiness_topic))
    if args.adaptive_only or args.live:
        try:
            show('RECOMMENDATIONS', service.get_recommendations(args.student_id))
            show('LEARNING SEQUENCE', service.get_learning_sequence(args.student_id))
        except AdaptiveConfigurationError as exc:
            parser.exit(1, f'Adaptive configuration blocked: {exc}\n')
    if not args.live: return
    print('Running reviewer-only live generation and validation (Ollama required)...', flush=True)
    draft = service.generate_assessment_draft(args.student_id, 'Functions', count=3,
                                               subtopic='Python function basics')
    show('REVIEWER DRAFT', draft)
    show('REVIEW REPORT', service.review_assessment(draft['assessment']))
    denied = service.release_assessment(draft['assessment'], args.student_id)
    assert denied['delivery_allowed'] is False and denied['student_payload'] is None
    show('UNAPPROVED DELIVERY BLOCKED', denied)
    show('REVIEWER TUTOR', service.tutor_review(args.student_id, 'Functions',
                                              'What does the def statement do in Python?'))
    print('Live smoke test only. No real approvals or mastery writes.')


if __name__ == '__main__':
    main()
