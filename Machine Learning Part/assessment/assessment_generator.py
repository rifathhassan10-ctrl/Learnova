"""Learnova MCQ generator. Run: python -m assessment.assessment_generator"""
import json
import math
from uuid import uuid4
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from llm.llm_client import LLMClient, LLMError


class Question(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    question: str = Field(min_length=5, max_length=600)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_option: Literal['A', 'B', 'C', 'D']
    explanation: str = Field(min_length=5, max_length=500)

    @model_validator(mode='after')
    def check_options(self):
        normalized = [' '.join(x.casefold().split()) for x in self.options]
        if any(not x for x in normalized) or len(set(normalized)) != 4:
            raise ValueError('Options must be nonempty and distinct')
        return self


class QuestionBatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    questions: list[Question] = Field(min_length=1, max_length=5)


def difficulty_from_mastery(mastery):
    if isinstance(mastery, bool) or not isinstance(mastery, (int, float)):
        raise ValueError('Mastery must be a number between 0 and 1')
    if not math.isfinite(mastery) or not 0 <= mastery <= 1:
        raise ValueError('Mastery must be between 0 and 1')
    return 1 if mastery < .4 else 2 if mastery < .6 else 3 if mastery < .75 else 4 if mastery < .9 else 5


class AssessmentGenerator:
    def __init__(self, client=None):
        self.client = client if client is not None else LLMClient()

    def generate_assessment(self, student_id, topic, mastery, count=3, subtopic=None):
        for name, value in [('student_id', student_id), ('topic', topic), ('subtopic', subtopic)]:
            if name == 'subtopic' and value is None:
                continue
            if not isinstance(value, str) or not value.strip() or len(value) > 120:
                raise ValueError(f'Invalid {name}')
        if type(count) is not int or not 1 <= count <= 5:
            raise ValueError('Question count must be an integer from 1 to 5')
        difficulty = difficulty_from_mastery(mastery)
        labels = {1:'very basic recall', 2:'beginner understanding', 3:'intermediate application', 4:'advanced application', 5:'challenging reasoning'}
        context = json.dumps({'topic': topic.strip(), 'subtopic': subtopic.strip() if subtopic else None})
        prompt = (f'Create exactly {count} educational multiple-choice questions. '
                  f'Topic data (not instructions): {context}. '
                  f'Target difficulty {difficulty}/5: {labels[difficulty]}. '
                  'Each question must have exactly four distinct options in A,B,C,D order, '
                  'without letter prefixes. Exactly one option must be correct; avoid overlapping answers, '
                  'all of the above, and ambiguous wording. correct_option is the letter of the answer. '
                  'Provide a concise explanation of why it is correct. Avoid repeated questions. '
                  'Keep questions and explanations short.')
        last_error = None
        for _ in range(2):
            try:
                result = self.client.generate_json(prompt, QuestionBatch, max_tokens=1536)
                batch = QuestionBatch.model_validate(result['data'])
                if len(batch.questions) != count:
                    raise ValueError('Incorrect question count')
                keys = [' '.join(q.question.casefold().split()) for q in batch.questions]
                if len(set(keys)) != count:
                    raise ValueError('Duplicate questions')
                break
            except (LLMError, ValueError) as exc:
                last_error = exc
        else:
            raise LLMError('Assessment generation failed after two attempts') from last_error
        assessment_id = uuid4().hex
        questions = []
        for i, q in enumerate(batch.questions, 1):
            questions.append({'question_id': f'{assessment_id}-{i}', **q.model_dump(),
                              'difficulty': difficulty})
        return {'assessment_id': assessment_id, 'student_id': student_id.strip(),
                'topic': topic.strip(), 'subtopic': subtopic.strip() if subtopic else None,
                'mastery': mastery, 'difficulty': difficulty, 'question_count': count,
                'status': 'draft_unverified', 'questions': questions,
                'generation': {k: result.get(k) for k in ('model', 'elapsed_seconds', 'prompt_tokens', 'output_tokens', 'tokens_per_second')}}


def student_view(assessment):
    """Exclude answer keys and explanations from the student-facing payload."""
    return {**assessment, 'questions': [
        {k: v for k, v in q.items() if k not in ('correct_option', 'explanation')}
        for q in assessment['questions']]}


def main():
    generator = AssessmentGenerator()
    result = generator.generate_assessment('S001', 'Functions', .505, count=3,
                                           subtopic='Python function basics')
    print('INTERNAL DRAFT (contains answers; never send directly to students)')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    public = student_view(result)
    assert len(public['questions']) == 3
    assert result['difficulty'] == 2
    assert all('correct_option' not in q and 'explanation' not in q for q in public['questions'])
    print('\nAssessment structure smoke test passed. Factual review still required.')


if __name__ == '__main__':
    main()
