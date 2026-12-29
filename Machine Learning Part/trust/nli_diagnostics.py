"""Compare original and atomic evidence. Run: python -m trust.nli_diagnostics"""
import json
from pathlib import Path
from trust.nli_engine import NLIEngine

ROOT = Path(__file__).resolve().parents[1] / 'knowledge_base'
THRESHOLD = 0.85
# Development diagnostics, not an independent benchmark.
CASES = [
    ('F1a', 'The def keyword in Python defines a function.', 'entailment'),
    ('F1a', 'def defines a function.', 'entailment'),
    ('F1a', 'The def statement does not define a function.', 'contradiction'),
    ('F2a', 'Dictionaries cannot be function arguments.', 'contradiction'),
    ('F3a', 'Dictionaries cannot be function arguments.', 'neutral'),
    ('F4a', 'Dictionaries cannot be function arguments.', 'neutral'),
    ('F3a', 'Calling without arguments always raises TypeError.', 'contradiction'),
    ('F3c', 'Omitting a required argument never raises TypeError.', 'contradiction'),
    ('F1c', 'Parameters are names in a function definition.', 'entailment'),
    ('F2b', 'Type annotations automatically enforce argument types at runtime.', 'contradiction'),
    ('F3b', 'Omitted arguments can use default parameter values.', 'entailment'),
    ('F4b', 'A bare return returns None.', 'entailment'),
    ('F4a', 'Python functions are faster than Java functions.', 'neutral'),
    ('F1d', 'Arguments are always integers.', 'neutral'),
]

def main():
    original = {f['id']: f for f in json.loads((ROOT / 'python_functions_knowledge.json').read_text(encoding='utf-8-sig'))}
    atomic = {f['id']: f for f in json.loads((ROOT / 'python_functions_atomic.json').read_text(encoding='utf-8-sig'))}
    engine = NLIEngine()
    stats = {k: {'matches': 0, 'strong_wrong': 0, 'strong_correct': 0} for k in ('original', 'atomic')}
    for i, (fid, claim, expected) in enumerate(CASES, 1):
        fact = atomic[fid]
        row = {'case': i, 'claim': claim, 'atomic_expected': expected}
        for mode, evidence in [('original', original[fact['parent_id']]), ('atomic', fact)]:
            # Parent passages can contain additional facts. Case 14 is
            # neutral for both F1d and its parent F1; labels are reviewed manually.
            pred = engine.predict(evidence['text'], claim)
            label = pred['verdict']
            score = pred['scores'][label]
            correct = label == expected
            stats[mode]['matches'] += int(correct)
            stats[mode]['strong_wrong'] += int(not correct and score >= THRESHOLD)
            stats[mode]['strong_correct'] += int(correct and score >= THRESHOLD)
            row[mode] = {'evidence_id': evidence['id'], 'premise': evidence['text'], 'verdict': label, 'scores': pred['scores'], 'match': correct}
        print(json.dumps(row, indent=2), flush=True)
    print(json.dumps({'cases': len(CASES), 'threshold': THRESHOLD, 'summary': stats}, indent=2))
    print('Development diagnostics only; no student delivery authorized.')

if __name__ == '__main__':
    main()
