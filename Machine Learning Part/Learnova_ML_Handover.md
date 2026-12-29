# Learnova — ML integration handover

Development prototype | 29 December 2026 | Python service, not an HTTP API

## Status

The unified service has passed 22/22 software self-tests on the developer's Windows environment. Both local adaptive snapshots were exercised using the existing Random Forest cache and real local CSV files. Earlier live smoke tests exercised Qwen generation, retrieval, NLI, risk, reliability and reviewer-only tutoring. Synthetic approval/grading tests exercised the gate and feedback preview. The new final regression script still needs to run on that environment; no production authentication, human approval storage, or transactional mastery commit has been demonstrated.

## Startup and dependencies

Run commands from the Machine Learning Part project root with the existing virtual environment active. Use the verified environment's `pip freeze` output, not guessed package versions. Keep local cached MiniLM embedding and NLI weights, the locally generated trusted `models/recommendation_model.joblib`, the existing `data/` directory, and both `knowledge_base/` JSON files. Ollama must be serving Qwen2.5:3b on the configured local endpoint for live generation or tutoring. No Ollama needed for profile, readiness, recommendations, deterministic grading, or the final non-LLM regression.

```powershell
python -m integration.ml_service
python -m integration.ml_service --adaptive-only
python -m integration.ml_service --adaptive-only --mastery-path data/topic_mastery_demo.csv
python -m integration.final_regression
python -m integration.ml_service --live
pip freeze > requirements_ml_final.txt
```

The model cache must match the content/history data signature and library versions. Load only trusted local Joblib files. Do not expose file paths or deserialization to clients. The adaptive adapter refuses a stale/missing cache; any retraining should be explicit, evaluated, and deployed separately. Mastery is refreshed per request; content, assessment history, engagement history and model are cached until the provider is recreated. Plan an explicit refresh strategy before serving changing production data.

## Service initialization

Local demonstration only:

```python
from integration.ml_service import LearnovaMLService, LocalMasteryLookup
from integration.adaptive_provider import AdaptiveProvider

lookup = LocalMasteryLookup()
service = LearnovaMLService(
    mastery_lookup=lookup,
    adaptive_provider=AdaptiveProvider(lookup, ranking='hybrid'),
)
```

One instance per backend worker, not per HTTP request. Model inference is lazy and ML operations are serialized within the service instance. Multiple workers may duplicate model memory; start with one worker and measure. Synchronous/blocking inference must not block an async HTTP event loop. Default approval lookup denies all releases. The service does not authenticate callers.

The production mastery callback must return trusted rows shaped like `[{"student_id":"S001","topic":"Functions","mastery_level":0.505}]`. CSV canonical input column is `topic_id`; the service callback/output uses `topic`. Mastery values are finite fractions from 0 to 1. Reject duplicate student/topic rows. Use the authenticated identity from the server, never a client-supplied identity. The provided adaptive provider uses local static catalog/history files; a production data provider needs separately validated database integration.

## Method contract and suggested HTTP boundaries

These routes are proposals, not implemented endpoints. Configure server-side role and ownership checks on every call.

| Python method | Suggested backend route / access | Return handling |
|---|---|---|
| `get_student_profile(sid)` | GET /me/mastery — student | Own topics, gap threshold |
| `get_knowledge_gaps(sid)` | GET /me/gaps — student | Own gaps sorted by mastery |
| `get_readiness(sid, topic)` | GET /me/readiness — student | status/result with prerequisites |
| `get_recommendations(sid, top_k=5)` | GET /me/recommendations — student | status/result list; top_k 1–50 |
| `get_learning_sequence(sid)` | GET /me/learning-sequence — student | status/result list; full-pool Learn/Practice ordering |
| `generate_assessment_draft(sid, topic, count=3, subtopic=None)` | POST /review/assessments — reviewer/authorized job | Private draft, answer keys and digest; never return raw result to student |
| `review_assessment(assessment)` | POST /review/assessments/{id}/verify — reviewer | Private validation, risk and reliability report |
| `release_assessment(assessment, sid)` | GET /me/assessments/{id} — student | Only `student_payload` after authorized delivery is committed |
| `submit_assessment(assessment, sid, responses, *, delivered_assessment_sha256, submission_id)` | POST /me/assessments/{id}/submit — student | Grade and preview, not a committed update; only curated result after commit |
| `tutor_review(sid, topic, query)` | POST /review/tutor — reviewer/authorized job | Private draft/evidence; never raw student output |

`sid` denotes the server-authenticated student or authorized target student resolved by reviewer access checks. `assessment` denotes a trusted stored snapshot. Neither these nor approval records, mastery, delivery fingerprints, verdicts, answer keys, correctness flags or scores may be accepted as authoritative from clients. Validate public request schemas, bound lengths/counts, rate-limit inference and map errors to safe responses. Do not log sensitive drafts or return internal tracebacks. No route for arbitrary model paths, simulated approvals, or test fixtures.

## Assessment workflow and approval storage

1. Generate and store a private draft; preserve the exact snapshot. Compute its SHA-256 via `trust.student_delivery_gate.assessment_digest`.
2. Run automated review. This is advisory only. The reviewer independently checks question clarity/context, exactly one valid answer, answer key and explanation against credible sources; correct or replace invalid content. Any edit invalidates a prior approval. Re-review the new snapshot.
3. An authenticated, authorized human reviewer records the approval against the exact snapshot. The backend must ensure record integrity, reviewer authorization, audit timestamps and revocation. See `POLICY_VERSION` and `CHECKS` in `trust.student_delivery_gate`; use the exact required keys rather than invented alternatives.
4. Configure `approval_lookup(assessment_id)` to return the authoritative latest approval/revocation or None. The record includes policy_version, status, approval_id, reviewer_id, assessment_id, student_id, assessment_sha256, and question_reviews (each question_id, checks with all required boolean checks true, review_note). Never synthesize approvals from NLI results or fixture code.
5. Resolve the latest approval and snapshot in a backend transaction or equivalent consistency protocol; call release. Persist the delivery record/digest and attempt identity before sending only student_payload. No active approval = deny. Use the exact delivered snapshot for grading.
6. Accept only selected answers (`[{"question_id":"q1","selected_option":"A"}]` etc.). Resolve the authenticated student's server-owned attempt and stored delivery digest. Call submit; grade is deterministic and mastery is preview-only. Commit grade, attempt consumption and mastery in one transaction with idempotency/unique constraints and concurrency control. Reject repeat grading or use a defined attempt policy; a submission ID alone is insufficient. Recheck active approval, ownership and snapshot identity within the transaction. Refresh recommendations after commit. No simulated test approval is a real review.

Do not expose the legacy ungated assessment-generator student_view path. Tutor responses are still reviewer-only; the assessment delivery gate is not a tutor approval mechanism. Build a separate approved tutor response workflow before exposing generated tutoring to students.

## Verified development results

| Metric | Result | Scope |
|---|---|---|
| Random Forest MAE / RMSE / R² | 10.89 / 13.64 / 0.4494 | Prior chronological synthetic-data score prediction evaluation |
| Historical average baseline MAE / RMSE | 11.73 / 14.89 | Same split |
| Claim verdict exact match V1 / V2 relative | 19/30 (63.33%) / 24/30 (80%) | Assistant-authored held-out cases |
| NLI comparisons V1 / V2 relative | 232 / 56 | 30 claims + 15 questions; 75.86% fewer comparisons, not latency |
| Assessment verdict exact match | 6/15 (40%) | All validator configurations; 0/5 valid questions supported |
| RAG review-ready | 4/6 | Six development queries; 4/5 answerable, one unnecessary abstention |
| Unified integration | 22/22 | Real gate/grader/risk/reliability, simulated AI and feedback in self-tests |
| S001 original vs demo | Functions .505 → .6085; gaps 3 → 2 | Separate synthetic mastery snapshots, not measured learning gains |
| Algorithms readiness | .505 → .6085 | Threshold .60; Functions prerequisite |
| Default hybrid recommendation | C023 (63.46219) → C034 (51.32193) | Actual unified adaptive output |
| Sequence | C023 Learn → C022 Practice; demo C031 Learn → C034 Practice | Actual unified adaptive output |

## Known limitations / release blockers

- Synthetic learning data and prerequisite graph; no demonstrated real student outcomes. Scores are predictions/ranking signals, not calibrated probabilities. Ranking comparison was developmental; default hybrid preserved.
- Knowledge base, assessment verification and tutoring limited to Python Functions. Current generator repeats ambiguous/incorrect questions; claim extraction is template-limited. NLI falsely contradicted two true held-out claims; no autonomous assessment approval.
- Risk is ordinal review priority, reliability is verification-process coverage/agreement, not a correctness probability. Citation support does not guarantee query-answer alignment or exhaustive claim extraction.
- Learn/Practice sequence may span different subtopics; no completed-content exclusion. Existing readiness logic is prerequisite prioritization, not a strict global content gate.
- Human review, backend role checks, immutable delivery records, secure storage, replay protection, atomic writes, privacy controls, audit logs, production data refresh and tutor-specific release workflow are pending. Do not deploy the prototype as an autonomous production student service.
- Final regression is syntax-checked here but must execute against the user's real project, CSV and cache. Current scripts do not implement FastAPI, Flutter, or database persistence.
