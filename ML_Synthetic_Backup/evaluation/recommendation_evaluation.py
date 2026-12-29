"""Fixed-cutoff offline evaluation; no production model or data writes."""
from pathlib import Path
import sys
import contextlib
import io
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recommendation import ml_recommendation as rec


def metrics(ranked, relevant):
    ranked = list(dict.fromkeys(ranked))
    hits = sum(x in relevant for x in ranked[:5])
    dcg = sum((x in relevant) / np.log2(i + 2) for i, x in enumerate(ranked[:10]))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(10, len(relevant))))
    return [hits / 5, hits / len(relevant), dcg / ideal, float(hits > 0)]


def main():
    _, content, assessments, engagement, _ = rec.load_data()
    assessments = assessments.copy()
    engagement = engagement.copy()
    for frame in (assessments, engagement):
        frame['timestamp'] = pd.to_datetime(frame['timestamp'], errors='raise')
        if frame['timestamp'].isna().any():
            raise ValueError('Missing timestamps')
    if content.content_id.duplicated().any():
        raise ValueError('Duplicate catalog IDs')
    if not set(assessments.content_id).union(engagement.content_id) <= set(content.content_id):
        raise ValueError('Unknown content IDs')
    if (assessments.max_score <= 0).any():
        raise ValueError('Invalid max_score')
    cutoff = assessments.timestamp.sort_values().iloc[int(len(assessments)*0.8)]
    if cutoff >= pd.Timestamp.now():
        raise ValueError('Evaluation cutoff must be in the past')
    a = assessments[assessments.timestamp < cutoff].copy()
    e = engagement[engagement.timestamp < cutoff].copy()
    # Fixed prediction time: no rolling updates during the held-out window.
    end = assessments.timestamp.max()
    held = engagement[(engagement.timestamp >= cutoff) & (engagement.timestamp <= end) & (engagement.event_type == 'completed')]
    training = rec.prepare_training_data(a, content, e, None)
    X = pd.get_dummies(training[rec.NUMERIC_FEATURES + rec.CATEGORICAL_FEATURES], columns=rec.CATEGORICAL_FEATURES).fillna(0)
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X, training.score_percentage)
    engine = rec.ContentRepresentation()
    engine.fit(content)
    # Historical mean assessment score is a proxy, not the live mastery algorithm.
    history = rec.prepare_assessment_data(a).groupby(['student_id','topic_id']).score_percentage.mean().div(100)
    popularity = e[e.event_type == 'completed'].groupby('content_id').size()
    topics = sorted(content.topic.unique())
    results = []
    skipped = 0
    candidate_recall = []
    lengths = []
    for student, group in held.groupby('student_id'):
        relevant = set(group.content_id)
        if student not in set(a.student_id):
            skipped += 1
            continue
        mastery = pd.DataFrame([{'student_id':student, 'topic_id':topic,
            'mastery_level':float(history.get((student,topic),0.0)),
            'last_updated':cutoff.isoformat()} for topic in topics])
        priorities, _ = rec.find_priority_topics(mastery, student)
        candidates = rec.generate_candidates(content, priorities)
        candidate_recall.append(len(relevant & set(candidates.content_id))/len(relevant))
        lengths.append(len(candidates))
        # Same full catalog relevance denominator and same candidate gate for all methods.
        with contextlib.redirect_stdout(io.StringIO()):
            hybrid = rec.generate_recommendations(student, model, X.columns, content,
                mastery, a, e, engine, top_k=10)
        base = candidates.copy()
        base['popularity'] = base.content_id.map(popularity).fillna(0)
        base['mastery'] = base.topic.map(mastery.set_index('topic_id').mastery_level)
        rankings = {'Learnova hybrid':hybrid.content_id.tolist(),
            'Popularity':base.sort_values(['popularity','content_id'],ascending=[False,True]).content_id.tolist(),
            'Knowledge gap':base.sort_values(['mastery','content_id']).content_id.tolist()}
        for name, ranked in rankings.items():
            results.append([student,name,*metrics(ranked,relevant)])
    if not results:
        raise ValueError('No eligible students with held-out completions')
    report = pd.DataFrame(results,columns=['student','method','Precision@5','Recall@5','NDCG@10','HitRate@5'])
    print('\nRECOMMENDATION EVALUATION — FIXED CUTOFF')
    print(f'Cutoff: {cutoff} | End: {end}')
    print(f'Training assessments: {len(a)} | Historical engagement: {len(e)}')
    print(f'Held-out completion events: {len(held)} | Evaluated students: {report.student.nunique()} | Cold-start students excluded: {skipped}')
    print(f'Mean candidate count: {np.mean(lengths):.2f} | Candidate relevance coverage: {np.mean(candidate_recall):.4f}')
    print(report.groupby('method',sort=False).mean(numeric_only=True).to_string(float_format=lambda x:f'{x:.4f}'))
    print('Macro averages; short lists count missing positions as misses. Empty candidate lists count as zero.')
    print('Relevance = unique held-out completed content, including repeat completions; not learning gain.')
    print('No production model or dataset modified.')


if __name__ == '__main__':
    assert np.allclose(metrics(['a','b'],{'a','c'}),[.2,.5,1/(1+1/np.log2(3)),1])
    assert metrics([],{'a'}) == [0,0,0,0]
    main()
