"""Development-only chronological ranking experiments; no production writes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recommendation import ml_recommendation as rec
from evaluation.recommendation_evaluation import metrics
from explainability.explanation_engine import RANKING_WEIGHTS, unit

KEYS = list(RANKING_WEIGHTS)
METRICS = ['Precision@5', 'Recall@5', 'NDCG@10', 'HitRate@5']
CURRENT = np.array(list(RANKING_WEIGHTS.values()), dtype=float)

def configurations():
    configs = {'Full hybrid': CURRENT, 'Knowledge gap': np.array([100,0,0,0,0,0]),
               'Gap + ML': np.array([70,30,0,0,0,0]),
               'Gap focused': np.array([50,15,10,10,5,10]),
               'Balanced alternative': np.array([40,20,10,15,5,10])}
    for i, key in enumerate(KEYS):
        w = CURRENT.copy(); w[i] = 0
        configs['Without ' + key] = w * 100 / w.sum()
    return configs

def build_cases(content, assessments, engagement, cutoff, end, model, columns, engine, inclusive=False):
    a = assessments[assessments.timestamp < cutoff].copy()
    e = engagement[engagement.timestamp < cutoff].copy()
    upper = engagement.timestamp <= end if inclusive else engagement.timestamp < end
    held = engagement[(engagement.timestamp >= cutoff) & upper & (engagement.event_type == 'completed')]
    history = rec.prepare_assessment_data(a).groupby(['student_id','topic_id']).score_percentage.mean().div(100)
    popularity = e[e.event_type == 'completed'].groupby('content_id').size()
    topics = sorted(content.topic.unique()); known = set(a.student_id)
    cases = []; skipped = 0
    for student, group in held.groupby('student_id'):
        if student not in known:
            skipped += 1; continue
        relevant = set(group.content_id)
        mastery = pd.DataFrame([dict(student_id=student, topic_id=t, mastery_level=float(history.get((student,t),0)), last_updated=cutoff.isoformat()) for t in topics])
        readiness = rec.ReadinessEngine(mastery=mastery)
        priority = {x['topic']: x for x in readiness.get_priority_topics(student)}
        c = rec.generate_candidates(content, list(priority))
        if not c.empty:
            c = rec.add_student_features(c, student, mastery, a, e, content)
            c = rec.predict_content_scores(model, columns, c)
            c = rec.add_content_similarity(c, engine)
            c['prerequisite_importance'] = c.topic.map(lambda t: min(1.,len(set(priority[t].get('blocks') or []))/2))
            c = c.sort_values('content_id')
            values = np.array([[1-unit(r.mastery_level),unit(r.predicted_score/100),unit(r.prerequisite_importance),unit(r.difficulty_match),unit(r.content_similarity),unit(r.format_preference)] for r in c.itertuples()], dtype=float)
        else:
            values = np.empty((0,6))
        ids = c.content_id.tolist()
        pop = c.content_id.map(popularity).fillna(0).to_numpy()
        cases.append((ids,values,pop,relevant))
    if not cases: raise ValueError('No eligible students in evaluation window')
    print(f'Window: {cutoff} to {end} | Students: {len(cases)} | Cold start excluded: {skipped} | Completions: {len(held)}')
    print(f'Mean candidates: {np.mean([len(c[0]) for c in cases]):.2f} | Candidate relevance coverage: {np.mean([len(set(c[0]) & c[3])/len(c[3]) for c in cases]):.4f}')
    return cases

def evaluate(cases, weights=None):
    rows = []
    for ids, values, pop, relevant in cases:
        scores = pop if weights is None else values @ weights
        # IDs are sorted; stable sorting gives deterministic ID tie breaking.
        order = np.argsort(-scores, kind='stable')
        rows.append(metrics([ids[i] for i in order], relevant))
    return np.mean(rows, axis=0)

def main():
    _, content, a, e, _ = rec.load_data()
    for frame in (a,e):
        frame['timestamp'] = pd.to_datetime(frame.timestamp, errors='raise')
        if frame.timestamp.isna().any(): raise ValueError('Missing timestamps')
    if content.content_id.duplicated().any(): raise ValueError('Duplicate catalog IDs')
    if not set(a.content_id).union(e.content_id) <= set(content.content_id): raise ValueError('Unknown content IDs')
    if (a.max_score <= 0).any(): raise ValueError('Invalid max_score')
    times = a.timestamp.sort_values().reset_index(drop=True)
    start, test, end = times.iloc[int(len(times)*.6)], times.iloc[int(len(times)*.8)], times.iloc[-1]
    if not start < test < end < pd.Timestamp.now(): raise ValueError('Invalid chronological windows')
    train = rec.prepare_training_data(a[a.timestamp < start], content, e[e.timestamp < start], None)
    X = pd.get_dummies(train[rec.NUMERIC_FEATURES + rec.CATEGORICAL_FEATURES], columns=rec.CATEGORICAL_FEATURES).fillna(0)
    model = RandomForestRegressor(n_estimators=100,max_depth=10,random_state=42).fit(X,train.score_percentage)
    engine = rec.ContentRepresentation(); engine.fit(content)
    print('\nRANKING OPTIMIZATION — DEVELOPMENT EXPERIMENT')
    print(f'Training records: {len(train)}')
    print('\nVALIDATION'); val = build_cases(content,a,e,start,test,model,X.columns,engine)
    configs = configurations()
    # Fixed seeded search; all weights nonnegative and sum to 100.
    rng = np.random.default_rng(42)
    search = list(configs.values()) + list(rng.dirichlet([4,2,1.5,1.5,1,1],size=200)*100)
    # Select only on validation NDCG; first configuration wins exact ties.
    best = max(search,key=lambda w:evaluate(val,w)[2])
    configs['Validation-selected'] = best
    print('\nSelected weights:')
    for k,w in zip(KEYS,best): print(f'{k}: {w:.4f}%')
    def report(cases):
        rows = {'Popularity':evaluate(cases)}
        rows.update({name:evaluate(cases,w) for name,w in configs.items()})
        print(pd.DataFrame.from_dict(rows,orient='index',columns=METRICS).to_string(float_format=lambda x:f'{x:.4f}'))
    report(val)
    print('\nLATER DEVELOPMENT TEST (previously examined period)')
    cases = build_cases(content,a,e,test,end,model,X.columns,engine,inclusive=True)
    report(cases)
    print('\nFixed training model; profiles updated only to each window start.')
    print('Same candidate gate and full-catalog relevance denominator for every method.')
    print('Proxy relevance: unique completed items; proxy mastery: historical mean, missing topics zero.')
    print('No production weights, model or datasets modified.')

if __name__ == '__main__':
    assert len(KEYS)==6 and np.isclose(CURRENT.sum(),100)
    assert np.allclose(evaluate([(['a','b'],np.array([[1,0,0,0,0,0],[0,1,0,0,0,0]]),np.array([1,0]),{'a'})],np.array([100,0,0,0,0,0])),[.2,1,1,1])
    main()
