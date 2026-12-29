"""Compare lexical and embedding retrieval. Run: python -m trust.evidence_retrieval_diagnostics"""
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1] / 'knowledge_base'
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
# Relevance labels, not NLI labels. Development examples only.
CASES = [
    ('The def keyword in Python defines a function.', {'F1a'}),
    ('Dictionaries cannot be function arguments.', {'F2a'}),
    ('Calling without arguments always raises TypeError.', {'F3a', 'F3c'}),
    ('Type annotations automatically enforce argument types at runtime.', {'F2b'}),
    ('A bare return returns None.', {'F4b'}),
    ('Omitted arguments can use default parameter values.', {'F3b'}),
    ('Parameters are names in a function definition.', {'F1c'}),
    ('Arguments are values supplied in a call.', {'F1d'}),
    ('Python functions are faster than Java functions.', set()),
    ('Python functions encrypt network traffic automatically.', set()),
]

def main():
    facts = json.loads((ROOT / 'python_functions_atomic.json').read_text(encoding='utf-8'))
    ids = [f['id'] for f in facts]
    if not ids or len(ids) != len(set(ids)) or not set.union(*(r for _, r in CASES)) <= set(ids):
        raise ValueError('Missing or duplicate evidence IDs')
    texts = [f['text'] for f in facts]
    queries = [q for q, _ in CASES]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b')
    corpus = vectorizer.fit_transform(texts)
    lexical = (vectorizer.transform(queries) @ corpus.T).toarray()
    print('Loading embedding model (first run may download weights)...', flush=True)
    model = SentenceTransformer(MODEL, device='cpu', trust_remote_code=False)
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    qvectors = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True)
    semantic = qvectors @ vectors.T
    methods = {'lexical': lexical, 'semantic': semantic, 'combined': .5 * lexical + .5 * semantic}
    for name, scores in methods.items():
        hits, recalls, reciprocal = [], [], []
        print('\nMETHOD:', name)
        for i, (query, relevant) in enumerate(CASES):
            order = sorted(range(len(ids)), key=lambda j: (-float(scores[i,j]), ids[j]))
            top = order[:3]
            found = set(ids[j] for j in top) & relevant
            if relevant:
                hits.append(int(ids[order[0]] in relevant))
                recalls.append(len(found)/len(relevant))
                reciprocal.append(next(1/(k+1) for k,j in enumerate(order) if ids[j] in relevant))
            print(json.dumps({'claim': query, 'relevant_ids': sorted(relevant), 'top3': [{'id': ids[j], 'score': round(float(scores[i,j]), 6), 'text': texts[j]} for j in top]}, ensure_ascii=False))
        print(json.dumps({'method': name, 'answerable_cases': len(hits), 'hit_at_1': float(np.mean(hits)), 'recall_at_3': float(np.mean(recalls)), 'mrr': float(np.mean(reciprocal))}, indent=2))
    print('Unanswerable cases are inspection-only; no relevance cutoff selected.')
    print('Similarity is not factual support. Development diagnostics only; no student delivery authorized.')

if __name__ == '__main__':
    main()
