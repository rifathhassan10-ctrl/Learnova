"""Learnova experimental relevance filter. Run: python -m trust.evidence_relevance_filter"""
import json
import math

ABSOLUTE_THRESHOLD = 0.39
RELATIVE_THRESHOLD = 0.65


class EvidenceRelevanceFilter:
    def __init__(self, retriever=None, relative_threshold=RELATIVE_THRESHOLD):
        if (isinstance(relative_threshold, bool)
                or not isinstance(relative_threshold, (int, float))
                or not math.isfinite(relative_threshold)
                or not 0 < relative_threshold <= 1):
            raise ValueError('relative_threshold must be in (0, 1]')
        self.relative_threshold = float(relative_threshold)
        if retriever is None:
            from trust.evidence_retriever import EvidenceRetriever
            retriever = EvidenceRetriever()
        self.retriever = retriever

    def filter_result(self, result):
        """Filter a combined retrieval result without changing its ranking."""
        if result['method'] != 'combined':
            raise ValueError('Relative threshold is intended for combined retrieval')
        if result['threshold'] != ABSOLUTE_THRESHOLD or result['lexical_weight'] != 0.5:
            raise ValueError('Unexpected retrieval configuration; reevaluate thresholds')
        baseline = result['candidates']
        if any(not math.isfinite(row['score']) or not ABSOLUTE_THRESHOLD <= row['score'] <= 1
               for row in baseline):
            raise ValueError('Invalid candidate score')
        best = max((row['score'] for row in baseline), default=None)
        cutoff = max(ABSOLUTE_THRESHOLD, self.relative_threshold * best) if best is not None else ABSOLUTE_THRESHOLD
        retained = []
        removed = []
        for row in baseline:
            item = {**row, 'relative_score': row['score'] / best}
            if row['score'] >= cutoff:
                retained.append(item)
            else:
                removed.append({**item, 'reason': 'Below relative relevance cutoff'})
        return {**result, 'absolute_threshold': ABSOLUTE_THRESHOLD,
                'relative_threshold': self.relative_threshold,
                'effective_threshold': cutoff, 'best_score': best,
                'baseline_candidates': baseline, 'candidates': retained,
                'removed_candidates': removed,
                'status': 'candidates_found' if retained else 'no_candidates',
                'delivery_allowed': False}

    def retrieve(self, query, top_k=3):
        result = self.retriever.retrieve(query, top_k=top_k,
                                         threshold=ABSOLUTE_THRESHOLD,
                                         method='combined', lexical_weight=0.5)
        return self.filter_result(result)


# New development probes. These labels are not passed to the retrieval engine.
# Relevant means the passage directly bears on the claim, not merely its topic.
# Empty sets mean insufficient direct evidence in this particular knowledge base.
PROBES = [
    ('A Python function is introduced using def.', {'F1a'}),
    ('Values passed into a function call are called arguments.', {'F1d'}),
    ('A Python function can receive a list as an argument.', {'F2a'}),
    ('Python does not automatically check argument types based solely on annotations.', {'F2b'}),
    ('Leaving out a mandatory argument causes TypeError.', {'F3c'}),
    ('A function with no required parameters accepts a call with zero arguments.', {'F3a'}),
    ('When a corresponding argument is omitted, its default parameter value is used.', {'F3b'}),
    ('An ordinary function reaching its end without a return value gives None.', {'F4b'}),
    ('Every function call needs at least one supplied argument.', {'F3a'}),
    ('A function call supplies argument values to parameters named in the definition.', {'F1c', 'F1d'}),
    ('Python functions have a fixed maximum recursion depth of exactly 500.', set()),
    ('Python functions automatically cache their return values.', set()),
    ('Python function parameter names must contain fewer than ten characters.', set()),
]


def metrics(records, key):
    tp = fp = fn = covered = answerable = empty_correct = empty_total = 0
    for result, relevant in records:
        found = {r['id'] for r in result[key]}
        tp += len(found & relevant)
        fp += len(found - relevant)
        fn += len(relevant - found)
        if relevant:
            answerable += 1
            covered += bool(found & relevant)
        else:
            empty_total += 1
            empty_correct += not found
    return {'relevant_retained': tp, 'relevant_total': tp + fn,
            'irrelevant_retained': fp, 'relevant_missed': fn,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'answerable_with_relevant_candidate': covered,
            'answerable_total': answerable,
            'unanswerable_with_no_candidates': empty_correct,
            'unanswerable_total': empty_total}


def evaluate(engine, cases, label):
    ids = {f['id'] for f in engine.retriever.facts}
    records = []
    print('\nDATASET:', label)
    for claim, relevant in cases:
        if not relevant <= ids:
            raise ValueError('Unknown labelled evidence ID')
        result = engine.retrieve(claim)
        records.append((result, relevant))
        print(json.dumps({'claim': claim, 'expected_ids': sorted(relevant),
                          'best_score': result['best_score'],
                          'effective_threshold': result['effective_threshold'],
                          'baseline': [{k: r[k] for k in ('id', 'score')} for r in result['baseline_candidates']],
                          'retained': [{k: r[k] for k in ('id', 'score')} for r in result['candidates']],
                          'removed': [{k: r[k] for k in ('id', 'score')} for r in result['removed_candidates']]}, ensure_ascii=False))
    summary = {'dataset': label, 'cases': len(cases),
               'baseline': metrics(records, 'baseline_candidates'),
               'relative_filter': metrics(records, 'candidates')}
    print(json.dumps(summary, indent=2))
    return summary


def main():
    from trust.evidence_retrieval_diagnostics import CASES
    print('Loading cached evidence embedding model...', flush=True)
    engine = EvidenceRelevanceFilter()
    print(f'Absolute cutoff: {ABSOLUTE_THRESHOLD}; relative cutoff: {RELATIVE_THRESHOLD}')
    evaluate(engine, CASES, 'existing_development_cases')
    evaluate(engine, PROBES, 'new_development_probes')
    print('Development diagnostics only. Thresholds are provisional, not calibrated.')
    print('Similarity is not factual support. No student delivery authorized.')


if __name__ == '__main__':
    main()
