"""Learnova NLI prototype. Run: python -m trust.nli_engine"""
import json
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = 'cross-encoder/nli-MiniLM2-L6-H768'


class NLIEngine:
    def __init__(self, model_id=MODEL_ID, local_files_only=False):
        self.model_id = model_id
        self.device = 'cpu'
        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, local_files_only=local_files_only, trust_remote_code=False,
            use_safetensors=True).to(self.device).eval()
        self.labels = {int(k): str(v).strip().lower() for k, v in self.model.config.id2label.items()}
        if set(self.labels) != {0, 1, 2} or set(self.labels.values()) != {'entailment', 'contradiction', 'neutral'}:
            raise ValueError(f'Unexpected model label mapping: {self.labels}; verify model configuration before inference')
        self.load_seconds = round(time.perf_counter() - start, 3)
        self.max_length = min(512, int(self.tokenizer.model_max_length), int(getattr(self.model.config, 'max_position_embeddings', 512)))

    def predict(self, premise, hypothesis):
        for name, value in [('premise', premise), ('hypothesis', hypothesis)]:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be nonempty text')
            if len(value) > 10000:
                raise ValueError(f'{name} is too long')
        start = time.perf_counter()
        inputs = self.tokenizer(premise, hypothesis, return_tensors='pt', truncation=False)
        token_count = inputs['input_ids'].shape[-1]
        if token_count > self.max_length:
            raise ValueError(f'Input has {token_count} tokens; limit is {self.max_length}. Split evidence into shorter passages.')
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0]
            probabilities = torch.softmax(logits.float(), dim=-1).tolist()
        scores = {self.labels[i]: float(p) for i, p in enumerate(probabilities)}
        verdict = max(scores, key=scores.get)
        return {'model': self.model_id, 'device': self.device, 'verdict': verdict,
                'scores': scores, 'input_tokens': token_count,
                'elapsed_seconds': round(time.perf_counter() - start, 4)}


def main():
    print('Loading NLI model (first run may download weights)...', flush=True)
    engine = NLIEngine()
    print('Device:', engine.device)
    print('Label mapping:', engine.labels)
    print('Model load seconds:', engine.load_seconds)
    premise = 'Python functions can accept integers, strings, lists and dictionaries as arguments.'
    cases = [
        (premise, 'A dictionary can be passed to a Python function.', 'entailment'),
        (premise, 'Python functions cannot accept dictionaries as arguments.', 'contradiction'),
        (premise, 'Dictionaries are faster than lists.', 'neutral'),
        ('Omitting a required function argument raises TypeError.', 'Omitting a required function argument never raises TypeError.', 'contradiction'),
        ('A bare return statement returns None.', 'A bare return statement returns None.', 'entailment'),
        ('The def statement defines a function.', 'Python was first released in 1991.', 'neutral'),
    ]
    matches = 0
    for i, (p, h, expected) in enumerate(cases, 1):
        result = engine.predict(p, h)
        matches += result['verdict'] == expected
        print(json.dumps({'case': i, 'premise': p, 'hypothesis': h, 'expected': expected, **result}, indent=2))
    print(f'Exact matches: {matches} / {len(cases)}')
    print('NLI smoke test finished. Scores are not calibrated truth probabilities.')
    print('No student delivery authorized.')


if __name__ == '__main__':
    main()
