"""Learnova evidence retrieval. Run: python -m trust.evidence_retriever"""
import json
import math
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

KB_PATH = Path(__file__).resolve().parents[1] / 'knowledge_base' / 'python_functions_atomic.json'
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


class EvidenceRetriever:
    def __init__(self, kb_path=KB_PATH, model=None, local_files_only=True):
        self.facts = json.loads(Path(kb_path).read_text(encoding='utf-8'))
        if not isinstance(self.facts, list) or not self.facts:
            raise ValueError('Knowledge base must be a nonempty list')
        for fact in self.facts:
            if not isinstance(fact, dict) or any(not isinstance(fact.get(k), str) or not fact[k].strip() for k in ('id', 'text', 'source')):
                raise ValueError('Invalid evidence record')
        if len({f['id'] for f in self.facts}) != len(self.facts):
            raise ValueError('Duplicate evidence IDs')
        texts = [f['text'] for f in self.facts]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b')
        self.corpus = self.vectorizer.fit_transform(texts)
        self.model = model if model is not None else SentenceTransformer(MODEL, device='cpu', trust_remote_code=False, local_files_only=local_files_only)
        self.vectors = self._encode(texts)

    def _encode(self, texts):
        vectors = np.asarray(self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True))
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ValueError('Invalid embedding output')
        return vectors

    def retrieve(self, query, top_k=3, threshold=0.39, method='combined', lexical_weight=0.5):
        if not isinstance(query, str) or not query.strip() or len(query) > 600:
            raise ValueError('Query must contain 1 to 600 characters')
        if type(top_k) is not int or top_k < 1:
            raise ValueError('top_k must be a positive integer')
        if method not in ('lexical', 'semantic', 'combined'):
            raise ValueError('Unknown retrieval method')
        for name, value in [('threshold', threshold), ('lexical_weight', lexical_weight)]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid {name}')
        query = query.strip()
        # Avoid silent semantic truncation of long inputs.
        if hasattr(self.model, 'tokenizer') and hasattr(self.model, 'max_seq_length'):
            if len(self.model.tokenizer(query, truncation=False)['input_ids']) > self.model.max_seq_length:
                raise ValueError('Query exceeds embedding token limit')
        lexical = (self.vectorizer.transform([query]) @ self.corpus.T).toarray()[0]
        semantic = (self._encode([query]) @ self.vectors.T)[0]
        lexical = np.clip(lexical, 0, 1)
        semantic = np.clip(semantic, -1, 1)
        combined = lexical_weight * lexical + (1 - lexical_weight) * semantic
        scores = {'lexical': lexical, 'semantic': semantic, 'combined': combined}[method]
        order = sorted(range(len(self.facts)), key=lambda j: (-float(scores[j]), self.facts[j]['id']))
        ranked = []
        for j in order[:top_k]:
            ranked.append({**self.facts[j], 'score': float(scores[j]), 'lexical_score': float(lexical[j]), 'semantic_score': float(semantic[j]), 'combined_score': float(combined[j])})
        candidates = [r for r in ranked if r['score'] >= threshold]
        return {'query': query, 'method': method, 'threshold': threshold, 'top_k': top_k,
                'lexical_weight': lexical_weight, 'status': 'candidates_found' if candidates else 'no_candidates',
                'candidates': candidates, 'ranked': ranked, 'delivery_allowed': False}


def main():
    from trust.evidence_retrieval_diagnostics import CASES
    print('Loading cached evidence embedding model...', flush=True)
    engine = EvidenceRetriever()
    tp = fp = total = empty_correct = empty_total = hits = answerable = 0
    for query, relevant in CASES:
        result = engine.retrieve(query)
        found = {r['id'] for r in result['candidates']}
        tp += len(found & relevant)
        fp += len(found - relevant)
        total += len(relevant)
        if relevant:
            answerable += 1
            hits += bool(found & relevant)
        else:
            empty_total += 1
            empty_correct += not found
        print(json.dumps({'query': query, 'expected_ids': sorted(relevant), **result}, ensure_ascii=False, indent=2))
    print(json.dumps({'relevant_retained': tp, 'relevant_total': total, 'irrelevant_retained': fp,
                      'precision': tp/(tp+fp) if tp+fp else None, 'recall': tp/total if total else None,
                      'answerable_with_relevant_candidate': hits, 'answerable_total': answerable,
                      'unanswerable_with_no_candidates': empty_correct, 'unanswerable_total': empty_total}, indent=2))
    print('Development diagnostics only. Similarity is not factual support. No student delivery authorized.')


if __name__ == '__main__':
    main()
