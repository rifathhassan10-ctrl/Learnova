"""Learnova retrieval-aware validator. Run: python -m trust.hybrid_validator_v2"""
import argparse
import copy
import json

from trust.claim_extractor import ClaimExtractor
from trust.evidence_relevance_filter import EvidenceRelevanceFilter
from trust.hybrid_validator import HybridValidator
from trust.nli_engine import NLIEngine


class HybridValidatorV2(HybridValidator):
    """Keep V1 question decisions, but score only retrieved atomic evidence."""

    def __init__(self, extractor=None, nli=None, relevance_filter=None,
                 threshold=0.85, filtering='relative'):
        if filtering not in ('absolute', 'relative'):
            raise ValueError('filtering must be absolute or relative')
        if nli is None:
            nli = NLIEngine(local_files_only=True)
        # V1 retains its original KB; V2 uses the filter's atomic KB for NLI.
        super().__init__(extractor=extractor, nli=nli, threshold=threshold)
        self.relevance_filter = (relevance_filter if relevance_filter is not None
                                 else EvidenceRelevanceFilter())
        self.filtering = filtering

    def verify_claim(self, claim):
        retrieval = self.relevance_filter.retrieve(claim, top_k=3)
        candidates = (retrieval['candidates'] if self.filtering == 'relative'
                      else retrieval['baseline_candidates'])
        evidence = []
        for fact in candidates:
            prediction = self.nli.predict(fact['text'], claim)
            evidence.append({
                'evidence_id': fact['id'], 'parent_id': fact.get('parent_id'),
                'source': fact['source'], 'text': fact['text'],
                'retrieval_score': fact['score'],
                'lexical_score': fact['lexical_score'],
                'semantic_score': fact['semantic_score'],
                'verdict': prediction['verdict'], 'scores': prediction['scores'],
            })
        supported = [e['evidence_id'] for e in evidence
                     if e['verdict'] == 'entailment'
                     and e['scores']['entailment'] >= self.threshold]
        contradicted = [e['evidence_id'] for e in evidence
                        if e['verdict'] == 'contradiction'
                        and e['scores']['contradiction'] >= self.threshold]
        verdict = ('conflicting' if supported and contradicted else
                   'supported' if supported else 'contradicted' if contradicted
                   else 'uncertain')
        reason = ('No evidence candidates passed retrieval filtering' if not candidates
                  else 'Conflicting NLI signals require review' if verdict == 'conflicting'
                  else 'No NLI signal reached the threshold' if verdict == 'uncertain'
                  else 'Provisional NLI signal on retrieved evidence; human review required')
        return {'claim': claim, 'verdict': verdict, 'reason': reason,
                'supporting_ids': supported, 'contradicting_ids': contradicted,
                'evidence': evidence, 'nli_comparisons': len(evidence),
                'retrieval': {'filtering': self.filtering,
                              'method': retrieval['method'],
                              'absolute_threshold': retrieval['absolute_threshold'],
                              'relative_threshold': retrieval['relative_threshold'],
                              'effective_threshold': (retrieval['effective_threshold']
                                  if self.filtering == 'relative' else retrieval['absolute_threshold']),
                              'ranked_ids': [r['id'] for r in retrieval['ranked']],
                              'baseline_ids': [r['id'] for r in retrieval['baseline_candidates']],
                              'candidate_ids': [r['id'] for r in candidates],
                              'removed_ids': [r['id'] for r in retrieval['removed_candidates']]
                                  if self.filtering == 'relative' else []},
                'delivery_allowed': False, 'semantic_review_required': True}


# Same development probes as the relevance-filter tests. These are claim-level
# reference verdicts for the supplied KB, not evidence-pair NLI labels.
# Multi-fact support may be missed by the current single-passage verifier.
CLAIM_CASES = [
    ('A Python function is introduced using def.', 'supported'),
    ('Values passed into a function call are called arguments.', 'supported'),
    ('A Python function can receive a list as an argument.', 'supported'),
    ('Python does not automatically check argument types based solely on annotations.', 'supported'),
    ('Leaving out a mandatory argument causes TypeError.', 'supported'),
    ('A function with no required parameters accepts a call with zero arguments.', 'supported'),
    ('When a corresponding argument is omitted, its default parameter value is used.', 'supported'),
    ('An ordinary function reaching its end without a return value gives None.', 'supported'),
    ('Every function call needs at least one supplied argument.', 'contradicted'),
    ('A function call supplies argument values to parameters named in the definition.', 'supported'),
    ('Python functions have a fixed maximum recursion depth of exactly 500.', 'uncertain'),
    ('Python functions automatically cache their return values.', 'uncertain'),
    ('Python function parameter names must contain fewer than ten characters.', 'uncertain'),
]


class DiagnosticExtractionCache:
    """Only for this test: reuse the same LLM extraction across validators."""
    def __init__(self, extractor):
        self.extractor = extractor
        self.cache = {}

    def extract_question(self, question):
        key = json.dumps(question, sort_keys=True, ensure_ascii=False)
        if key not in self.cache:
            self.cache[key] = self.extractor.extract_question(question)
        return copy.deepcopy(self.cache[key])


def claim_diagnostics(engines):
    counts = {name: {'matches': 0, 'nli_comparisons': 0,
                     'unsupported_claims_given_decisive_verdict': 0,
                     'contradicted_claims_supported': 0,
                     'supported_claims_withheld': 0}
              for name in engines}
    for claim, expected in CLAIM_CASES:
        row = {'claim': claim, 'expected': expected, 'results': {}}
        for name, engine in engines.items():
            result = engine.verify_claim(claim)
            actual = result['verdict']
            c = counts[name]
            c['matches'] += int(actual == expected)
            c['nli_comparisons'] += len(result['evidence'])
            c['unsupported_claims_given_decisive_verdict'] += int(
                expected == 'uncertain' and actual in ('supported', 'contradicted'))
            c['contradicted_claims_supported'] += int(expected == 'contradicted' and actual == 'supported')
            c['supported_claims_withheld'] += int(expected == 'supported' and actual != 'supported')
            row['results'][name] = {'verdict': actual,
                'compared_ids': [e['evidence_id'] for e in result['evidence']],
                'supporting_ids': result['supporting_ids'],
                'contradicting_ids': result['contradicting_ids']}
        print(json.dumps(row, ensure_ascii=False))
    print(json.dumps({'claim_cases': len(CLAIM_CASES), 'summary': counts}, indent=2))


def assessment_diagnostics(engines):
    rows = [
        ("What does the 'def' keyword do in Python?",
         ['Defines a function', 'Defines a class', 'Defines a loop', 'Defines a variable'],
         'A', 'def defines a function.'),
        ('Which of the following is not a valid Python function parameter type?',
         ['Integer', 'String', 'List', 'Dictionary'],
         'D', 'Dictionaries cannot be function arguments.'),
        ('What is the result of calling a function without any arguments?',
         ['An error', 'The function is skipped', "The function's default arguments are used", "The function's return value is undefined"],
         'A', 'Calling without arguments always raises TypeError.'),
    ]
    draft = {'assessment_id': 'hybrid-v2-regression-001', 'topic': 'Functions',
             'question_count': len(rows), 'questions': [
                 dict(question_id=str(i), question=q, options=o, correct_option=a, explanation=e)
                 for i, (q, o, a, e) in enumerate(rows, 1)]}
    expected = ['supported', 'rejected', 'rejected']
    summary = {}
    for name, engine in engines.items():
        result = engine.validate_assessment(draft)
        actual = [r['verdict'] for r in result['reviews']]
        print('\nVALIDATOR:', name)
        for review in result['reviews']:
            print(json.dumps({'question_id': review['question_id'], 'verdict': review['verdict'],
                              'reason': review.get('reason'), 'extraction_error': review.get('extraction', {}).get('error'),
                              'options': {k: {'verdict': v['verdict'], 'supporting_ids': v['supporting_ids'],
                                              'contradicting_ids': v['contradicting_ids'],
                                              'compared_ids': [e['evidence_id'] for e in v['evidence']]}
                                          for k, v in review['option_reviews'].items()},
                              'explanations': [{'claim': v['claim'], 'verdict': v['verdict'],
                                                'supporting_ids': v['supporting_ids'],
                                                'contradicting_ids': v['contradicting_ids'],
                                                'compared_ids': [e['evidence_id'] for e in v['evidence']]}
                                               for v in review['explanation_reviews']]}, ensure_ascii=False))
        summary[name] = {'expected': expected, 'actual': actual,
                         'matches': sum(a == b for a, b in zip(actual, expected)),
                         'invalid_not_supported': sum(v != 'supported' for v in actual[1:]),
                         'delivery_allowed': result['delivery_allowed']}
        assert result['delivery_allowed'] is False
        assert all(r['delivery_allowed'] is False for r in result['reviews'])
    print(json.dumps({'assessment_summary': summary}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--claims-only', action='store_true', help='Skip LLM extraction and assessment tests')
    args = parser.parse_args()
    print('Loading cached NLI and embedding models...', flush=True)
    nli = NLIEngine(local_files_only=True)
    relevance_filter = EvidenceRelevanceFilter()
    extractor = DiagnosticExtractionCache(ClaimExtractor()) if not args.claims_only else object()
    engines = {'v1_original': HybridValidator(extractor=extractor, nli=nli),
               'v2_absolute': HybridValidatorV2(extractor=extractor, nli=nli,
                   relevance_filter=relevance_filter, filtering='absolute'),
               'v2_relative': HybridValidatorV2(extractor=extractor, nli=nli,
                   relevance_filter=relevance_filter, filtering='relative')}
    print('\nCLAIM DIAGNOSTICS')
    claim_diagnostics(engines)
    if not args.claims_only:
        print('\nASSESSMENT REGRESSION (Ollama required)')
        assessment_diagnostics(engines)
    print('Development diagnostics only. No calibrated confidence or student delivery authorized.')


if __name__ == '__main__':
    main()
