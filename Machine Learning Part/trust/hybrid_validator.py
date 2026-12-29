"""Learnova hybrid assessment validator. Run: python -m trust.hybrid_validator"""
import json
from pathlib import Path
from trust.claim_extractor import ClaimExtractor
from trust.nli_engine import NLIEngine

KB_PATH = Path(__file__).resolve().parents[1] / 'knowledge_base' / 'python_functions_knowledge.json'


class HybridValidator:
    def __init__(self, extractor=None, nli=None, kb_path=KB_PATH, threshold=0.85):
        if not 0.5 < threshold <= 1:
            raise ValueError('Invalid NLI threshold')
        self.threshold = threshold
        self.facts = json.loads(Path(kb_path).read_text(encoding='utf-8'))
        if not self.facts or len({f['id'] for f in self.facts}) != len(self.facts):
            raise ValueError('Empty knowledge base or duplicate evidence IDs')
        self.extractor = extractor if extractor is not None else ClaimExtractor()
        self.nli = nli if nli is not None else NLIEngine()

    def verify_claim(self, claim):
        evidence = []
        for fact in self.facts:
            prediction = self.nli.predict(fact['text'], claim)
            evidence.append({'evidence_id': fact['id'], 'source': fact['source'],
                             'text': fact['text'], 'verdict': prediction['verdict'],
                             'scores': prediction['scores']})
        supported = [e['evidence_id'] for e in evidence if e['verdict'] == 'entailment' and e['scores']['entailment'] >= self.threshold]
        contradicted = [e['evidence_id'] for e in evidence if e['verdict'] == 'contradiction' and e['scores']['contradiction'] >= self.threshold]
        verdict = ('conflicting' if supported and contradicted else 'supported' if supported else 'contradicted' if contradicted else 'uncertain')
        return {'claim': claim, 'verdict': verdict, 'supporting_ids': supported,
                'contradicting_ids': contradicted, 'evidence': evidence}

    def review_question(self, question):
        result = {'question_id': question.get('question_id') if isinstance(question, dict) else None,
                  'verdict': 'uncertain', 'delivery_allowed': False,
                  'semantic_review_required': True, 'option_reviews': {},
                  'explanation_reviews': [], 'threshold': self.threshold}
        def finish(verdict, reason):
            result.update(verdict=verdict, reason=reason)
            return result
        try:
            if not isinstance(question, dict):
                return finish('uncertain', 'Invalid question input')
            extraction = self.extractor.extract_question(question)
            result['extraction'] = extraction
            if extraction.get('error'):
                return finish('uncertain', 'Extraction failed')
            result['explanation_reviews'] = [self.verify_claim(c) for c in extraction['explanation_claims']]
            if extraction['extraction_method'] == 'context_rule' and extraction['missing_context'] is True:
                return finish('rejected', extraction['context_reason'])
            if extraction['status'] != 'extracted_unverified' or extraction['extraction_method'] != 'template' or extraction['missing_context'] is not False:
                return finish('uncertain', 'Extraction not eligible for automated verdict')
            claims = extraction['option_claims']
            if len(claims) != 4 or {c['option'] for c in claims} != set('ABCD'):
                return finish('uncertain', 'Incomplete option claims')
            result['option_reviews'] = {c['option']: self.verify_claim(c['claim']) for c in claims}
            # Parameter and argument types are distinct concepts. Do not silently rewrite them.
            if any('parameter type' in c['claim'].casefold() for c in claims):
                result['terminology_warning'] = 'Evidence about argument values may not establish parameter terminology.'
            options = {k: v['verdict'] for k, v in result['option_reviews'].items()}
            explanations = [v['verdict'] for v in result['explanation_reviews']]
            supported = [k for k, v in options.items() if v == 'supported']
            result['supported_options'] = supported
            key = question['correct_option']
            if 'conflicting' in options.values() or 'conflicting' in explanations:
                return finish('uncertain', 'Conflicting evidence requires review')
            if 'contradicted' in explanations:
                return finish('rejected', 'Explanation contains a contradicted claim')
            if result.get('terminology_warning'):
                return finish('uncertain', result['terminology_warning'])
            if options[key] == 'contradicted':
                return finish('rejected', 'Generated answer key contradicted')
            if len(supported) > 1 or all(v == 'contradicted' for v in options.values()):
                return finish('rejected', 'Multiple supported options or all options contradicted')
            if supported == [key] and all(v == 'contradicted' for k, v in options.items() if k != key) and explanations and all(v == 'supported' for v in explanations):
                return finish('supported', 'Evidence supports key and explanation and contradicts distractors; human review still required')
            return finish('uncertain', 'Insufficient evidence for a unique verified answer and explanation')
        except Exception as exc:
            return finish('uncertain', f'Verification failed: {type(exc).__name__}: {exc}')

    def validate_assessment(self, assessment):
        questions = assessment['questions']
        if not questions or len(questions) != assessment['question_count']:
            raise ValueError('Invalid question count')
        if assessment['topic'].strip().casefold() not in {'functions', 'python functions'}:
            reviews = [{'question_id': q.get('question_id'), 'verdict': 'uncertain', 'reason': 'Topic outside knowledge base', 'delivery_allowed': False} for q in questions]
        else:
            reviews = [self.review_question(q) for q in questions]
        return {'assessment_id': assessment['assessment_id'], 'status': 'human_review_required', 'delivery_allowed': False,
                'reviews': reviews, 'counts': {v: sum(r['verdict'] == v for r in reviews) for v in ('supported', 'rejected', 'uncertain')}}


def main():
    print('Loading hybrid validator...', flush=True)
    validator = HybridValidator()
    rows = [
        ("What does the 'def' keyword do in Python?", ['Defines a function','Defines a class','Defines a loop','Defines a variable'], 'A', 'def defines a function.'),
        ('Which of the following is not a valid Python function parameter type?', ['Integer','String','List','Dictionary'], 'D', 'Dictionaries cannot be function arguments.'),
        ('What is the result of calling a function without any arguments?', ['An error','The function is skipped',"The function's default arguments are used","The function's return value is undefined"], 'A', 'Calling without arguments always raises TypeError.')]
    draft = {'assessment_id': 'hybrid-regression-001', 'topic': 'Functions', 'question_count': 3,
             'questions': [dict(question_id=str(i), question=q, options=o, correct_option=a, explanation=e) for i,(q,o,a,e) in enumerate(rows,1)]}
    result = validator.validate_assessment(draft)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    actual = [r['verdict'] for r in result['reviews']]
    expected = ['supported', 'rejected', 'rejected']
    print('Expected factual verdicts:', expected)
    print('Actual:', actual)
    print('Exact matches:', sum(a == b for a,b in zip(actual,expected)), '/ 3')
    print('Invalid questions not supported:', sum(v != 'supported' for v in actual[1:]), '/ 2')
    print('No student delivery authorized. Threshold is provisional, not calibrated.')


if __name__ == '__main__':
    main()
