"""Read-only adaptive adapter for LearnovaMLService.

Uses the existing readiness, recommendation and sequence implementations.
Mastery is refreshed on each call; content/history/model are a startup snapshot.
Only use a trusted locally created Joblib artifact; never load client uploads.
No training, CSV writes or database writes are performed by this adapter.
"""
import math
from pathlib import Path
from threading import RLock

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class AdaptiveConfigurationError(RuntimeError):
    pass


def json_value(value):
    """Convert pandas/numpy outputs into strict JSON-compatible values."""
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ValueError('Non-string output key')
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_value(v) for v in value]
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float):
        if math.isnan(value):
            return None  # missing optional metadata, not an invented zero
        if not math.isfinite(value):
            raise ValueError('Infinite adaptive output')
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'Unsupported adaptive output type: {type(value).__name__}')


class AdaptiveProvider:
    def __init__(self, mastery_lookup, *, ranking='hybrid', data_dir=None, model_path=None):
        if not callable(mastery_lookup):
            raise TypeError('Trusted mastery lookup required')
        if ranking not in ('hybrid', 'optimized'):
            raise ValueError('Unknown ranking profile')
        self._lookup = mastery_lookup
        self.ranking = ranking
        self.data_dir = Path(data_dir) if data_dir is not None else ROOT / 'data'
        self.model_path = Path(model_path) if model_path is not None else ROOT / 'models' / 'recommendation_model.joblib'
        self._lock = RLock()
        self._resources = None

    def _snapshot(self, student_id):
        from readiness.readiness_engine import ReadinessEngine, PREREQUISITES
        if not isinstance(student_id, str) or not student_id.strip() or student_id != student_id.strip():
            raise ValueError('Invalid authenticated student ID')
        rows = self._lookup(student_id)
        if not isinstance(rows, list) or not rows:
            raise ValueError('No student mastery records')
        result, seen = [], set()
        for row in rows:
            if not isinstance(row, dict) or row.get('student_id') != student_id:
                raise ValueError('Mastery ownership mismatch')
            topic, mastery = row.get('topic'), row.get('mastery_level')
            if not isinstance(topic, str) or not topic.strip() or topic != topic.strip():
                raise ValueError('Invalid mastery topic')
            if topic not in PREREQUISITES:
                raise ValueError(f'Topic not in development prerequisite graph: {topic}')
            if topic.casefold() in seen:
                raise ValueError('Duplicate mastery topic')
            if (isinstance(mastery, bool) or not isinstance(mastery, (int, float))
                    or not math.isfinite(mastery) or not 0 <= mastery <= 1):
                raise ValueError('Invalid mastery value')
            seen.add(topic.casefold())
            result.append({'student_id': student_id, 'topic_id': topic, 'mastery_level': float(mastery)})
        frame = pd.DataFrame(result)
        return frame, ReadinessEngine(mastery=frame)

    def get_readiness(self, student_id, topic):
        with self._lock:
            _, engine = self._snapshot(student_id)
            mastery = engine.get_student_mastery(student_id)
            if topic not in mastery:
                raise ValueError('No mastery record for topic')
            result = engine.calculate_readiness(topic, mastery)
            result['blocking_prerequisites'] = engine.find_blocking_prerequisites(topic, mastery)
            result['next_prerequisite'] = engine.find_next_prerequisite(topic, mastery)
            result['student_id'] = student_id
            return json_value(result)

    def _load_resources(self):
        if self._resources is not None:
            return self._resources
        from recommendation import ml_recommendation as rec
        if not self.model_path.is_file():
            raise AdaptiveConfigurationError('Trusted recommendation model missing; run the existing training CLI explicitly.')
        # Match original pd.read_csv defaults so existing cache signatures remain valid.
        content = pd.read_csv(self.data_dir / 'content_catalog.csv')
        assessments = pd.read_csv(self.data_dir / 'assessment_scores.csv')
        engagement = pd.read_csv(self.data_dir / 'engagement_logs.csv')
        signature = rec.model_signature(assessments, content, engagement)
        bundle = joblib.load(self.model_path)  # trusted local artifact ONLY
        if not isinstance(bundle, dict) or bundle.get('signature') != signature:
            raise AdaptiveConfigurationError('Recommendation cache signature mismatch; inspect inputs and library versions before explicit retraining.')
        model, columns = bundle.get('model'), bundle.get('model_columns')
        if model is None or columns is None or not callable(getattr(model, 'predict', None)):
            raise AdaptiveConfigurationError('Invalid recommendation model bundle')
        if list(getattr(model, 'feature_names_in_', [])) != list(columns):
            raise AdaptiveConfigurationError('Saved feature schema mismatch')
        if content.empty or content['content_id'].duplicated().any():
            raise AdaptiveConfigurationError('Empty content catalog or duplicate content IDs')
        engine = rec.ContentRepresentation()
        engine.fit(content.copy(deep=True))
        self._resources = (rec, model, columns, content, assessments, engagement, engine)
        return self._resources

    def _ranked(self, student_id):
        frame, _ = self._snapshot(student_id)
        rec, model, columns, content, assessments, engagement, engine = self._load_resources()
        # Full ranked set, not just UI top-K: sequence must see the best Video
        # and Practice for the top-ranked topic even if one falls below top-K.
        result = rec.generate_recommendations(student_id=student_id, model=model,
            model_columns=columns, content=content.copy(deep=True), mastery=frame,
            assessments=assessments.copy(deep=True), engagement=engagement.copy(deep=True),
            content_engine=engine, top_k=len(content), ranking=self.ranking)
        if not isinstance(result, pd.DataFrame):
            raise TypeError('Unexpected recommendation result')
        if not result.empty:
            for col in ('predicted_score', 'recommendation_score', 'mastery_level'):
                if not np.isfinite(pd.to_numeric(result[col], errors='raise')).all():
                    raise ValueError(f'Non-finite required recommendation score: {col}')
        return rec, result

    @staticmethod
    def _records(frame):
        # Keep public content fields, ranking features and explanations only.
        # No raw student assessment or engagement history is returned.
        fields = ['content_id', 'title', 'topic', 'subtopic', 'format', 'difficulty',
                  'duration_minutes', 'mastery_level', 'predicted_score', 'knowledge_gap',
                  'content_similarity', 'format_preference', 'difficulty_match',
                  'prerequisite_importance', 'recommendation_score', 'ranking_profile',
                  'reason', 'structured_explanation', 'learning_stage']
        return json_value(frame[[c for c in fields if c in frame.columns]].to_dict('records'))

    def get_recommendations(self, student_id, top_k=5):
        if type(top_k) is not int or not 1 <= top_k <= 50:
            raise ValueError('top_k must be an integer from 1 to 50')
        with self._lock:
            _, result = self._ranked(student_id)
            return self._records(result.head(top_k))

    def get_learning_sequence(self, student_id):
        with self._lock:
            rec, result = self._ranked(student_id)
            sequence = rec.generate_learning_sequence(result)
            return self._records(sequence)
