"""Learnova local LLM gateway. Run: python -m llm.llm_client"""
import json
import time

import httpx
import ollama
from pydantic import BaseModel


class LLMError(RuntimeError):
    """Local model or response failure."""


class LLMClient:
    def __init__(self, model='qwen2.5:3b', host='http://127.0.0.1:11434',
                 timeout=120.0, context=4096):
        self.model = model
        self.client = ollama.Client(host=host, timeout=timeout)
        self.context = context

    def _call(self, method, **kwargs):
        try:
            return method(**kwargs)
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError) as exc:
            raise LLMError(f'Ollama request failed: {exc}') from exc

    def check_connection(self):
        result = self._call(self.client.list)
        names = [item.model for item in result.models]
        return {'connected': True, 'model_available': self.model in names,
                'installed_models': names}

    def get_model_info(self):
        return self._call(self.client.show, model=self.model).model_dump(mode='json')

    def chat(self, messages, temperature=0.2, max_tokens=768, schema=None):
        if not messages or any(m.get('role') not in ('system', 'user', 'assistant')
                               or not isinstance(m.get('content'), str)
                               for m in messages):
            raise ValueError('Provide valid text chat messages')
        if not 0 <= temperature <= 1 or not 1 <= max_tokens < self.context:
            raise ValueError('Invalid temperature or output token limit')
        kwargs = dict(model=self.model, messages=messages, stream=False,
                      options={'temperature': temperature, 'num_ctx': self.context,
                               'num_predict': max_tokens})
        if schema is not None:
            kwargs['format'] = schema
        start = time.perf_counter()
        response = self._call(self.client.chat, **kwargs)
        elapsed = time.perf_counter() - start
        if response.done_reason == 'length':
            raise LLMError('Output token limit reached; response may be incomplete')
        content = response.message.content
        if not content or not content.strip():
            raise LLMError('Model returned an empty response')
        count = response.eval_count or 0
        duration = response.eval_duration or 0
        return {'model': self.model, 'content': content,
                'elapsed_seconds': round(elapsed, 3),
                'prompt_tokens': response.prompt_eval_count,
                'output_tokens': count,
                'tokens_per_second': round(count * 1e9 / duration, 2) if duration else None}

    def generate_response(self, prompt, system='You are Learnova, an educational assistant.',
                          temperature=0.2, max_tokens=768):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Prompt must be nonempty text')
        return self.chat([{'role': 'system', 'content': system},
                          {'role': 'user', 'content': prompt}], temperature, max_tokens)

    def generate_json(self, prompt, response_model: type[BaseModel], max_tokens=768):
        schema = response_model.model_json_schema()
        result = self.chat([
            {'role': 'system', 'content': 'Return only JSON matching the supplied schema. Do not invent facts.'},
            {'role': 'user', 'content': prompt + '\nJSON schema: ' + json.dumps(schema)}
        ], temperature=0, max_tokens=max_tokens, schema=schema)
        try:
            validated = response_model.model_validate_json(result['content'])
        except ValueError as exc:
            raise LLMError('Generated JSON failed schema validation') from exc
        result['data'] = validated.model_dump(mode='json')
        return result


class DemoExplanation(BaseModel):
    topic: str
    explanation: str
    example: str


def main():
    client = LLMClient()
    status = client.check_connection()
    print('Connection:', status)
    if not status['model_available']:
        raise LLMError('Required model is not installed')
    print('\nTEXT TEST')
    print(json.dumps(client.generate_response('Explain Python functions in two sentences.'), indent=2))
    print('\nJSON TEST')
    result = client.generate_json('Explain Python functions briefly with a simple Python code example.', DemoExplanation)
    print(json.dumps(result, indent=2))
    print('\nLLM client smoke tests passed (not a factual accuracy benchmark).')


if __name__ == '__main__':
    main()
