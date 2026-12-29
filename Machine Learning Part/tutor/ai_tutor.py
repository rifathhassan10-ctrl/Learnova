"""Learnova reviewer-only personalized tutor.
Run: python -m tutor.ai_tutor [--profile-only | --live]
"""
import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

MASTERY_PATH = Path(__file__).resolve().parents[1] / 'data' / 'topic_mastery.csv'
SUPPORTED_TOPIC = 'Functions'
GAP_THRESHOLD = 0.60


def text_field(value, name, max_length=120):
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise ValueError(f'Invalid {name}')
    return value.strip()


def topic_name(value):
    value = text_field(value, 'topic')
    return SUPPORTED_TOPIC if value.casefold() in ('functions', 'python functions') else value


def mastery_value(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('Mastery must be a finite number from 0 to 1')
    return float(value)


def load_topic_mastery(student_id, topic, path=MASTERY_PATH):
    """Read-only adapter for the existing local mastery snapshot.
    Production must instead obtain the profile from trusted backend storage.
    """
    student_id = text_field(student_id, 'student_id')
    topic = topic_name(topic)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        # Existing Learnova CSV uses topic_id; the public tutor profile uses topic.
        headers = reader.fieldnames or []
        if not {'student_id', 'topic_id', 'mastery_level'} <= set(headers):
            raise ValueError('Mastery CSV requires student_id, topic_id, mastery_level columns')
        if len(headers) != len(set(headers)):
            raise ValueError('Duplicate mastery CSV columns')
        rows = [r for r in reader if r.get('student_id') == student_id
                and topic_name(r.get('topic_id')).casefold() == topic.casefold()]
    if len(rows) != 1:
        raise ValueError('Expected exactly one mastery row for student and topic')
    return {'student_id': student_id, 'topic': topic,
            'mastery_level': mastery_value(float(rows[0]['mastery_level']))}


def learning_strategy(mastery):
    """Deterministic teaching recommendation, not a new learned model."""
    m = mastery_value(mastery)
    if m < .40:
        difficulty, approach = 1, 'relearn_foundations'
        steps = ['Review the definition and prerequisites.', 'Use a short worked example after review.', 'Attempt a basic check for understanding.']
    elif m < .60:
        difficulty, approach = 2, 'guided_practice'
        steps = ['Review the core concept.', 'Use a reviewed example with step-by-step guidance.', 'Try a similar practice question.']
    elif m < .75:
        difficulty, approach = 3, 'independent_practice'
        steps = ['Recall the concept without notes.', 'Try a reviewed application question.', 'Review mistakes and reasoning.']
    elif m < .90:
        difficulty, approach = 4, 'application_practice'
        steps = ['Apply the concept in a new context.', 'Explain the reasoning.', 'Check edge cases using reviewed material.']
    else:
        difficulty, approach = 5, 'challenge_and_reinforce'
        steps = ['Try a reviewed challenge.', 'Explain the solution and its limits.', 'Revisit the concept after a delay.']
    return {'mastery_level': m, 'knowledge_gap': m < GAP_THRESHOLD,
            'gap_threshold': GAP_THRESHOLD, 'recommended_difficulty': difficulty,
            'approach': approach, 'reviewer_teaching_plan': steps}


class PersonalizedTutor:
    def __init__(self, rag=None):
        self._rag = rag  # Lazy initialization: invalid inputs never load models.

    def respond(self, query, trusted_profile, authenticated_student_id):
        """Internal reviewer result. Identity/profile must come from server, not client.
        This class does not authenticate identities or authorize student delivery.
        """
        result = {'status': 'invalid_input', 'reason': '', 'student_id': None,
                  'topic': None, 'learning_strategy': None, 'rag_status': None,
                  'reviewer_draft': None, 'reviewer_evidence': [], 'statement_reviews': [],
                  'nli_comparisons': 0, 'generation_attempted': False,
                  'human_review_required': True, 'delivery_allowed': False,
                  'query_answer_alignment_verified': False,
                  'claim_completeness_verified': False, 'mastery_update_applied': False}
        try:
            student_id = text_field(authenticated_student_id, 'student_id')
            query = text_field(query, 'query', 600)
            if not isinstance(trusted_profile, dict):
                raise ValueError('Invalid profile')
            if text_field(trusted_profile.get('student_id'), 'profile student_id') != student_id:
                result.update(status='access_denied', reason='Profile ownership mismatch')
                return result
            topic = topic_name(trusted_profile.get('topic'))
            strategy = learning_strategy(trusted_profile.get('mastery_level'))
        except ValueError as exc:
            result['reason'] = str(exc)
            return result
        result.update(student_id=student_id, topic=topic, learning_strategy=strategy)
        if topic != SUPPORTED_TOPIC:
            result.update(status='unsupported_topic', reason='Tutor knowledge base currently covers Python Functions only')
            return result
        try:
            if self._rag is None:
                from rag.rag_pipeline import RAGPipeline
                self._rag = RAGPipeline()
            # Keep profile metadata out of the model prompt. Only the question
            # is passed; users should not include private information in it.
            rag = self._rag.answer(query)
            allowed = {'draft_ready_for_review', 'draft_requires_revision', 'insufficient_evidence',
                       'invalid_citations', 'invalid_query', 'error'}
            if (not isinstance(rag, dict) or rag.get('status') not in allowed
                    or rag.get('query') != query or rag.get('delivery_allowed') is not False
                    or rag.get('human_review_required') is not True):
                raise ValueError('Unexpected RAG result')
            status = rag['status']
            result['rag_status'] = status
            if status in ('error', 'invalid_query', 'invalid_citations'):
                result.update(status='review_blocked', reason='RAG could not produce a usable draft')
                return result
            evidence = rag['evidence']
            if (not isinstance(evidence, list) or len(evidence) > 3
                    or any(not isinstance(e, dict) or any(not isinstance(e.get(k), str) or not e[k].strip()
                           for k in ('id', 'text', 'source')) for e in evidence)
                    or len({e['id'] for e in evidence}) != len(evidence)):
                raise ValueError('Invalid evidence')
            comparisons = rag['nli_comparisons']
            attempted = rag['generation_attempted']
            if type(comparisons) is not int or comparisons < 0 or type(attempted) is not bool:
                raise ValueError('Invalid RAG diagnostics')
            result.update(reviewer_evidence=deepcopy(evidence), nli_comparisons=comparisons,
                          generation_attempted=attempted)
            if status == 'insufficient_evidence':
                # Retrieved facts are reviewer candidates, not a verified answer.
                result.update(status='review_evidence_only' if evidence else 'insufficient_evidence',
                              reason='Generator abstained; inspect retrieved facts' if evidence
                              else 'No evidence passed retrieval filtering')
                return result
            from rag.rag_pipeline import GroundedDraft
            draft = GroundedDraft.model_validate(rag['reviewer_draft'])
            if draft.decision != 'answer' or not evidence or not attempted:
                raise ValueError('Missing answer draft')
            ids = {e['id'] for e in evidence}
            if any(not set(s.evidence_ids) <= ids for s in draft.statements):
                raise ValueError('Unknown citation')
            reviews = rag['statement_reviews']
            if not isinstance(reviews, list) or len(reviews) != len(draft.statements):
                raise ValueError('Incomplete statement reviews')
            for statement, review in zip(draft.statements, reviews):
                if (not isinstance(review, dict) or review.get('statement') != statement.text
                        or review.get('cited_ids') != statement.evidence_ids
                        or review.get('signal') not in ('aligned', 'uncertain', 'conflicting', 'contradicted')):
                    raise ValueError('Mismatched statement review')
            if status == 'draft_ready_for_review' and any(r['signal'] != 'aligned' for r in reviews):
                raise ValueError('Inconsistent ready status')
            result.update(status=status, reason='Human review required before any student-facing use',
                          reviewer_draft=draft.model_dump(mode='json'), statement_reviews=deepcopy(reviews))
        except Exception:
            # No raw exception or partial generated content in a failed result.
            result.update(status='review_blocked', reason='Tutor component failed',
                          reviewer_draft=None, reviewer_evidence=[], statement_reviews=[])
        return result


def self_test():
    from rag.rag_pipeline import RAGPipeline
    fact = {'id':'F1a','text':'The def statement defines a function.',
            'source':'https://docs.python.org/3/tutorial/controlflow.html#defining-functions','score':.8}
    class Filter:
        def __init__(self, rows): self.rows, self.calls = rows, 0
        def retrieve(self, query, top_k=3):
            self.calls += 1
            return {'candidates': self.rows, 'baseline_candidates': self.rows}
    class Client:
        def __init__(self, abstain=False): self.abstain, self.prompts = abstain, []
        def generate_json(self, prompt, schema, max_tokens):
            self.prompts.append(prompt)
            return {'data': {'decision':'insufficient_evidence','statements':[]} if self.abstain else
                    {'decision':'answer','statements':[{'text':fact['text'],'evidence_ids':['F1a']}]}}
    class NLI:
        def __init__(self, label): self.label = label
        def predict(self, premise, hypothesis):
            scores = dict.fromkeys(('entailment','contradiction','neutral'), .02)
            scores[self.label] = .96
            return {'verdict':self.label,'scores':scores}
    def make(rows=None, abstain=False, label='entailment'):
        f, c = Filter([fact] if rows is None else rows), Client(abstain)
        return PersonalizedTutor(RAGPipeline(f,c,NLI(label))), f, c
    p = {'student_id':'S001','topic':'Functions','mastery_level':.505}
    q = 'What does def do?'
    count = 0
    def check(name, condition):
        nonlocal count
        if not condition: raise AssertionError(name)
        count += 1
        print('PASS:', name)
    t,f,c=make(); r=t.respond(q,p,'S001')
    check('real RAG interface, aligned reviewer-only draft',r['status']=='draft_ready_for_review' and r['reviewer_draft'] is not None and r['delivery_allowed'] is False and r['human_review_required'] is True)
    check('mastery .505 selects guided practice',r['learning_strategy']['recommended_difficulty']==2 and r['learning_strategy']['knowledge_gap'] is True)
    check('profile metadata not sent to generator',len(c.prompts)==1 and 'S001' not in c.prompts[0] and '0.505' not in c.prompts[0])
    high=t.respond(q,{**p,'mastery_level':.92},'S001')
    check('same factual question, different teaching strategy',high['learning_strategy']['recommended_difficulty']==5 and high['reviewer_draft']==r['reviewer_draft'] and f.calls==2)
    check('mastery boundaries', [learning_strategy(m)['recommended_difficulty'] for m in (0,.4,.6,.75,.9,1)]==[1,2,3,4,5,5] and not learning_strategy(.6)['knowledge_gap'])
    check('no mastery writes or factual alignment guarantee',r['mastery_update_applied'] is False and r['query_answer_alignment_verified'] is False and r['claim_completeness_verified'] is False and p['mastery_level']==.505)
    t,f,c=make(rows=[]); r=t.respond(q,p,'S001'); check('no candidates, no generation',r['status']=='insufficient_evidence' and not c.prompts and r['reviewer_draft'] is None)
    t,f,c=make(abstain=True); r=t.respond(q,p,'S001'); check('generator abstention keeps reviewer evidence only',r['status']=='review_evidence_only' and len(r['reviewer_evidence'])==1 and r['reviewer_draft'] is None and r['delivery_allowed'] is False)
    t,f,c=make(label='contradiction'); r=t.respond(q,p,'S001'); check('adverse NLI draft remains reviewer-only',r['status']=='draft_requires_revision' and not r['delivery_allowed'])
    t,f,c=make(); r=t.respond(q,p,'S002'); check('ownership mismatch skips retrieval',r['status']=='access_denied' and f.calls==0 and r['student_id'] is None)
    r=t.respond(q,{**p,'topic':'SQL'},'S001'); check('unsupported topic skips retrieval',r['status']=='unsupported_topic' and f.calls==0)
    r=t.respond(' ',p,'S001'); check('invalid query skips retrieval',r['status']=='invalid_input' and f.calls==0)
    check('invalid mastery values blocked',all(t.respond(q,{**p,'mastery_level':m},'S001')['status']=='invalid_input' for m in (True,-.1,1.1,float('nan'),'0.5')) and f.calls==0)
    class BadRAG:
        def answer(self, query): return {'query':query,'status':'draft_ready_for_review','delivery_allowed':True,'human_review_required':False}
    r=PersonalizedTutor(BadRAG()).respond(q,p,'S001'); check('unexpected delivery state blocked',r['status']=='review_blocked' and r['delivery_allowed'] is False and r['reviewer_draft'] is None)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'mastery.csv'
        sample = ('student_id,topic_id,mastery_level,last_updated\n'
                  'S001,Python Basics,0.704,2026-09-25\n'
                  'S001,Loops,0.645,2026-09-23\n'
                  'S001,Arrays,0.685,2026-09-23\n'
                  'S001,Functions,0.505,2026-09-22\n'
                  'S002,Functions,0.8,2026-09-22\n')
        path.write_text(sample, encoding='utf-8')
        check('read-only local mastery adapter (topic_id schema)',
              load_topic_mastery('S001','Python Functions',path)==p
              and path.read_text(encoding='utf-8')==sample)
        demo = Path(tmp) / 'demo.csv'
        demo_sample = sample.replace('0.505,2026-09-22', '0.6085,2026-12-20')
        demo.write_text(demo_sample, encoding='utf-8-sig')
        before = demo.read_bytes()
        demo_profile = load_topic_mastery('S001','Functions',demo)
        check('demo mastery and UTF-8 BOM', demo_profile=={**p,'mastery_level':.6085}
              and learning_strategy(demo_profile['mastery_level'])['recommended_difficulty']==3
              and not learning_strategy(demo_profile['mastery_level'])['knowledge_gap']
              and demo.read_bytes()==before and path.read_text(encoding='utf-8')==sample)
        check('student and topic rows selected exactly',
              load_topic_mastery('S002','Functions',path)['mastery_level']==.8
              and load_topic_mastery('S001','Loops',path)['mastery_level']==.645)
        def blocked(student, topic):
            try: load_topic_mastery(student, topic, path)
            except ValueError: return True
            return False
        check('missing student or topic blocked',blocked('S003','Functions') and blocked('S001','SQL'))
        path.write_text(sample+'S001,Functions,0.9,2026-09-23\n',encoding='utf-8')
        check('duplicate mastery row blocked',blocked('S001','Functions'))
        path.write_text(sample.replace('topic_id','topic',1),encoding='utf-8')
        check('incorrect CSV schema blocked',blocked('S001','Functions'))
        path.write_text(sample.replace('topic_id','topic_id,topic_id',1),encoding='utf-8')
        check('duplicate CSV columns blocked',blocked('S001','Functions'))
    print(f'Self-tests passed: {count}/{count} (simulated inference, not factual accuracy).')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--profile-only', action='store_true')
    mode.add_argument('--live', action='store_true')
    parser.add_argument('--student', default='S001')
    parser.add_argument('--topic', default='Functions')
    parser.add_argument('--mastery-path', type=Path, default=MASTERY_PATH)
    args = parser.parse_args()
    self_test()
    if args.profile_only or args.live:
        try:
            profile = load_topic_mastery(args.student, args.topic, args.mastery_path)
        except (ValueError, OSError, TypeError) as exc:
            raise SystemExit(f'Profile loading failed: {exc}')
        print(json.dumps({'profile':profile,'learning_strategy':learning_strategy(profile['mastery_level']),
                          'mastery_update_applied':False},indent=2))
        if args.live:
            print('Running reviewer-only tutor with cached models (Ollama required)...',flush=True)
            tutor=PersonalizedTutor()
            for q in ('What does the def statement do in Python?',
                      'Does Python enforce argument types automatically from annotations?',
                      'How does a Python function encrypt network traffic automatically?'):
                print(json.dumps({'query':q,**tutor.respond(q,profile,args.student)},indent=2,ensure_ascii=False),flush=True)
    print('No student delivery authorized and no mastery writes performed.')


if __name__ == '__main__':
    main()
