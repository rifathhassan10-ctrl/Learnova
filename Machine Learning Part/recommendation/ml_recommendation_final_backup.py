import pandas as pd

import numpy as np

import sys

import os
import argparse
import hashlib
import tempfile
import joblib
import sklearn

# =========================================================

# PROJECT PATH

# =========================================================

PROJECT_ROOT = os.path.dirname(

    os.path.dirname(

        os.path.abspath(__file__)

    )

)

if PROJECT_ROOT not in sys.path:

    sys.path.append(PROJECT_ROOT)

# =========================================================

# MACHINE LEARNING IMPORTS

# =========================================================

from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import train_test_split

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================

# LEARNOVA MODULE IMPORTS

# =========================================================

from readiness.readiness_engine import ReadinessEngine
from explainability.explanation_engine import ExplanationEngine, ranking_contributions, get_ranking_weights

from content.content_representation import (

    ContentRepresentation

)

# =========================================================

# FILE PATHS

# =========================================================

DATA_PATH = os.path.join(PROJECT_ROOT, "data")

# =========================================================

# LOAD DATA

# =========================================================

def load_data():

    students = pd.read_csv(

        f"{DATA_PATH}/students.csv"

    )

    content = pd.read_csv(

        f"{DATA_PATH}/content_catalog.csv"

    )

    assessments = pd.read_csv(

        f"{DATA_PATH}/assessment_scores.csv"

    )

    engagement = pd.read_csv(

        f"{DATA_PATH}/engagement_logs.csv"

    )

    mastery = pd.read_csv(

        f"{DATA_PATH}/topic_mastery.csv"

    )

    print(

        "All PS4 datasets loaded successfully!"

    )

    return (

        students,

        content,

        assessments,

        engagement,

        mastery

    )

# =========================================================

# PREPARE ASSESSMENT DATA

# =========================================================

def prepare_assessment_data(assessments):

    assessments = assessments.copy()

    assessments["score_percentage"] = (

        assessments["score"]

        /

        assessments["max_score"]

    ) * 100

    assessments["score_percentage"] = (

        assessments["score_percentage"]

        .clip(0, 100)

    )

    return assessments

# =========================================================

# PREPARE ENGAGEMENT DATA

# =========================================================

def prepare_engagement_data(engagement):

    engagement = engagement.copy()

    engagement_summary = (

        engagement

        .groupby(

            [

                "student_id",

                "content_id"

            ],

            as_index=False

        )

        .agg(

            average_time_spent=(

                "time_spent_seconds",

                "mean"

            ),

            total_time_spent=(

                "time_spent_seconds",

                "sum"

            ),

            interaction_count=(

                "event_type",

                "count"

            )

        )

    )

    return engagement_summary
# =========================================================
# CALCULATE CONTENT-TYPE PREFERENCE
# =========================================================

def calculate_format_preference(
    student_id,
    content,
    engagement
):

    student_engagement = engagement[
        engagement["student_id"] == student_id
    ].copy()

    if student_engagement.empty:
        return {}

    student_engagement = student_engagement.merge(
        content[
            [
                "content_id",
                "format"
            ]
        ],
        on="content_id",
        how="left"
    )

    student_engagement["engagement_value"] = np.where(
        student_engagement["event_type"] == "completed",
        2.0,
        1.0
    )

    format_scores = (
        student_engagement
        .groupby("format")["engagement_value"]
        .sum()
    )

    if format_scores.sum() == 0:
        return {}

    format_preferences = (
        format_scores / format_scores.sum()
    ).to_dict()

    return format_preferences


# =========================================================
# CALCULATE DIFFICULTY MATCH
# =========================================================

def calculate_difficulty_match(
    mastery,
    content_difficulty
):

    if mastery < 0.40:
        ideal_difficulty = 1

    elif mastery < 0.60:
        ideal_difficulty = 2

    elif mastery < 0.75:
        ideal_difficulty = 3

    elif mastery < 0.90:
        ideal_difficulty = 4

    else:
        ideal_difficulty = 5

    distance = abs(
        content_difficulty -
        ideal_difficulty
    )

    difficulty_match = max(
        0,
        1 - (distance / 4)
    )

    return difficulty_match

# =========================================================

# PREPARE TRAINING DATA

# =========================================================

def prepare_training_data(assessments, content, engagement, mastery):
    # Current mastery is intentionally excluded from historical prediction.
    a = prepare_assessment_data(assessments)
    a["timestamp"] = pd.to_datetime(a["timestamp"], errors="raise")
    e = engagement.copy()
    e["timestamp"] = pd.to_datetime(e["timestamp"], errors="raise")
    if a["timestamp"].isna().any() or e["timestamp"].isna().any():
        raise ValueError("Missing event timestamps")
    if (a["max_score"] <= 0).any():
        raise ValueError("Invalid max_score")
    data = a.merge(content, on="content_id", how="left", validate="many_to_one")
    if data[["difficulty", "duration_minutes", "format"]].isna().any().any():
        raise ValueError("Missing content metadata")
    histories = dict(tuple(a.groupby(["student_id", "topic_id"])))
    events = dict(tuple(e.groupby(["student_id", "content_id"])))
    features = []
    for row in data.itertuples(index=False):
        h = histories[(row.student_id, row.topic_id)]
        h = h[h["timestamp"] < row.timestamp]
        g = events.get((row.student_id, row.content_id))
        if g is not None:
            g = g[g["timestamp"] < row.timestamp]
        features.append((h["score_percentage"].mean() if len(h) else 0.0,
                         len(h),
                         g["time_spent_seconds"].mean() if g is not None and len(g) else 0.0))
    data[["average_score", "total_attempts", "average_time_spent"]] = pd.DataFrame(features, index=data.index)
    return data.sort_values("timestamp").reset_index(drop=True)


NUMERIC_FEATURES = ["average_score", "total_attempts", "average_time_spent", "difficulty", "duration_minutes"]
CATEGORICAL_FEATURES = ["format"]


def train_recommendation_model(data):
    data = data.sort_values("timestamp").reset_index(drop=True)
    cutoff = data.iloc[int(len(data) * 0.8)]["timestamp"]
    train = data[data["timestamp"] < cutoff]
    test = data[data["timestamp"] >= cutoff]
    if len(train) < 2 or len(test) < 2:
        raise ValueError("Insufficient chronological training/test records")
    fields = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = pd.get_dummies(train[fields], columns=CATEGORICAL_FEATURES).fillna(0)
    X_test = pd.get_dummies(test[fields], columns=CATEGORICAL_FEATURES).reindex(columns=X_train.columns, fill_value=0).fillna(0)
    y_train, y_test = train["score_percentage"], test["score_percentage"]
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    baseline = np.where(test["total_attempts"] > 0, test["average_score"], y_train.mean())
    print("Chronological evaluation (rolling historical features)")
    print(f"Train: {len(train)} | Test: {len(test)} | Cutoff: {cutoff}")
    for name, pred in [("Random Forest", predictions), ("Historical average baseline", baseline)]:
        print(f"{name}: MAE={mean_absolute_error(y_test, pred):.2f} | RMSE={np.sqrt(mean_squared_error(y_test, pred)):.2f} | R2={r2_score(y_test, pred):.4f}")
    print("ML recommendation model trained successfully!")
    return model, X_train.columns


MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "recommendation_model.joblib")
MODEL_SCHEMA_VERSION = 1


def model_signature(assessments, content, engagement):
    # Hash the actual loaded inputs, not the changing mastery snapshot.
    digest = hashlib.sha256()
    for frame in (assessments, content, engagement):
        digest.update(frame.to_csv(index=False).encode("utf-8"))
        digest.update(b"\x00")
    return {
        "data_hash": digest.hexdigest(),
        "schema_version": MODEL_SCHEMA_VERSION,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    }


def load_or_train_model(assessments, content, engagement, mastery,
                        retrain=False, model_path=MODEL_PATH):
    signature = model_signature(assessments, content, engagement)
    if not retrain and os.path.isfile(model_path):
        # Only load trusted, locally generated Joblib artifacts.
        bundle = joblib.load(model_path)
        if bundle.get("signature") == signature:
            model, columns = bundle["model"], bundle["model_columns"]
            if list(model.feature_names_in_) != list(columns):
                raise ValueError("Saved feature schema mismatch; use --retrain")
            print("Saved recommendation model loaded successfully!")
            return model, columns
        print("Training inputs or model version changed; retraining.")
    elif retrain:
        print("Manual retraining requested.")
    else:
        print("No saved model found; training a new model.")

    data = prepare_training_data(assessments, content, engagement, mastery)
    model, columns = train_recommendation_model(data)
    bundle = {"signature": signature, "model": model,
              "model_columns": columns}
    directory = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(suffix=".joblib", dir=directory)
    os.close(fd)
    try:
        joblib.dump(bundle, temporary, compress=3)
        os.replace(temporary, model_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    print(f"Recommendation model saved: {model_path}")
    return model, columns


def find_knowledge_gaps(

    mastery,

    student_id,

    threshold=0.70

):

    student_mastery = mastery[

        mastery["student_id"] == student_id

    ].copy()

    gaps = student_mastery[

        student_mastery["mastery_level"]

        < threshold

    ].copy()

    return gaps

# =========================================================

# BUILD STUDENT MASTERY DICTIONARY

# =========================================================

def build_mastery_dictionary(

    mastery,

    student_id

):

    student_mastery = mastery[

        mastery["student_id"] == student_id

    ]

    mastery_dictionary = {}

    for _, row in student_mastery.iterrows():

        mastery_dictionary[

            row["topic_id"]

        ] = float(

            row["mastery_level"]

        )

    return mastery_dictionary

# =========================================================

# FIND PRIORITY TOPICS

# =========================================================

def find_priority_topics(

    mastery,

    student_id,

    threshold=0.70

):

    readiness_engine = ReadinessEngine(mastery=mastery)

    priority_data = readiness_engine.get_priority_topics(

        student_id

    )

    priority_topics = [

        item["topic"]

        for item in priority_data

    ]

    mastery_dictionary = readiness_engine.get_student_mastery(

        student_id

    )

    return (

        priority_topics,

        mastery_dictionary

    )

def generate_candidates(

    content,

    priority_topics

):

    candidates = content[

        content["topic"].isin(

            priority_topics

        )

    ].copy()

    return candidates

# =========================================================

# ADD STUDENT FEATURES

# =========================================================

def add_student_features(

    candidates,

    student_id,

    mastery,

    assessments,

    engagement,
    
    content

):

    candidates = candidates.copy()
    now = pd.Timestamp.now()
    assessments = assessments[pd.to_datetime(assessments["timestamp"]) < now].copy()
    engagement = engagement[pd.to_datetime(engagement["timestamp"]) < now].copy()

    # -----------------------------------------------------

    # Student mastery

    # -----------------------------------------------------

    student_mastery = mastery[

        mastery["student_id"] == student_id

    ][

        [

            "topic_id",

            "mastery_level"

        ]

    ].rename(

        columns={

            "topic_id": "topic"

        }

    )

    candidates = candidates.merge(

        student_mastery,

        on="topic",

        how="left"

    )

    # -----------------------------------------------------

    # Assessment history

    # -----------------------------------------------------

    assessments = prepare_assessment_data(

        assessments

    )

    student_assessments = assessments[

        assessments["student_id"] == student_id

    ]

    score_summary = (

        student_assessments

        .groupby(

            "topic_id",

            as_index=False

        )

        .agg(

            average_score=(

                "score_percentage",

                "mean"

            ),

            total_attempts=("score_percentage", "count")

        )

        .rename(

            columns={

                "topic_id": "topic"

            }

        )

    )

    candidates = candidates.merge(

        score_summary,

        on="topic",

        how="left"

    )

    # -----------------------------------------------------

    # Engagement

    # -----------------------------------------------------

    student_engagement = engagement[

        engagement["student_id"] == student_id

    ]

    engagement_summary = (

        student_engagement

        .groupby(

            "content_id",

            as_index=False

        )

        .agg(

            average_time_spent=(

                "time_spent_seconds",

                "mean"

            )

        )

    )

    candidates = candidates.merge(

        engagement_summary,

        on="content_id",

        how="left"

    )

    # -----------------------------------------------------

    # Fill missing values

    # -----------------------------------------------------

    candidates["mastery_level"] = (

        candidates["mastery_level"]

        .fillna(0)

    )

    candidates["average_score"] = (

        candidates["average_score"]

        .fillna(0)

    )

    candidates["total_attempts"] = (

        candidates["total_attempts"]

        .fillna(0)

    )

    candidates["average_time_spent"] = (

        candidates["average_time_spent"]

        .fillna(0)

    )

    # -----------------------------------------------------

    # Content-type preference

    # -----------------------------------------------------

    format_preferences = calculate_format_preference(

        student_id,

        content,

        engagement

    )

    candidates["format_preference"] = (

        candidates["format"]

        .map(format_preferences)

        .fillna(0)

    )
    
    # Difficulty matching

    candidates["difficulty_match"] = candidates.apply(
        lambda row: calculate_difficulty_match(
            row["mastery_level"],
            row["difficulty"]
    ),
    axis=1
)

    return candidates

# =========================================================

# PREDICT CONTENT SCORES

# =========================================================

def predict_content_scores(

    model,

    model_columns,

    candidates

):

    features = candidates[

        NUMERIC_FEATURES

        +

        CATEGORICAL_FEATURES

    ].copy()

    features = pd.get_dummies(

        features,

        columns=CATEGORICAL_FEATURES

    )

    # Make prediction columns match training columns

    features = features.reindex(

        columns=model_columns,

        fill_value=0

    )

    features = features.fillna(0)

    predictions = model.predict(

        features

    )

    candidates["predicted_score"] = (

        predictions

    )

    return candidates

# =========================================================

# ADD CONTENT SIMILARITY

# =========================================================

def add_content_similarity(

    candidates,

    content_engine

):

    candidates = candidates.copy()

    if candidates.empty:

        candidates["content_similarity"] = []

        return candidates

    similarity_values = []

    # -----------------------------------------------------

    # Calculate similarity between each candidate and its

    # priority topic.

    # -----------------------------------------------------

    for _, row in candidates.iterrows():

        topic = row["topic"]

        content_id = row["content_id"]

        try:

            # Find similarity of this candidate

            # against the topic query.

            topic_results = (

                content_engine.find_topic_content(

                    topic,

                    top_k=len(

                        content_engine.content_data

                    )

                )

            )

            match = topic_results[

                topic_results["content_id"]

                == content_id

            ]

            if match.empty:

                similarity = 0.0

            else:

                similarity = float(

                    match.iloc[0][

                        "similarity_score"

                    ]

                )

        except Exception:

            similarity = 0.0

        similarity_values.append(

            similarity

        )

    candidates["content_similarity"] = (

        similarity_values

    )

    return candidates

# =========================================================

# CALCULATE RECOMMENDATION SCORE

# =========================================================

def calculate_recommendation_score(

    candidates, ranking="hybrid"

):

    candidates = candidates.copy()

    # -----------------------------------------------------

    # Knowledge gap factor

    # -----------------------------------------------------

    candidates["knowledge_gap"] = (

        1 -

        candidates["mastery_level"]

    )

    # -----------------------------------------------------

    # Difficulty suitability

    # -----------------------------------------------------

    candidates["difficulty_factor"] = np.where(

        candidates["mastery_level"] < 0.50,

        # Weak student → prefer easier content

        np.where(

            candidates["difficulty"] <= 2,

            1.15,

            0.90

        ),

        # Moderate mastery

        np.where(

            candidates["difficulty"] <= 3,

            1.05,

            0.95

        )

    )

    # -----------------------------------------------------

    # Content similarity factor

    # -----------------------------------------------------

    candidates["similarity_factor"] = (

        1 +

        candidates["content_similarity"]

    )

    # -----------------------------------------------------

    # Content-type preference factor

    # -----------------------------------------------------

    candidates["format_factor"] = (

        1 +

        candidates["format_preference"]

    )
    
    candidates["difficulty_match_factor"] = (
    0.75 +
    0.50 * candidates["difficulty_match"]
)

    # -----------------------------------------------------

    # Final recommendation score

    # -----------------------------------------------------

    candidates["recommendation_score"] = (

        candidates["predicted_score"]

        *

        (

            1 +

            candidates["knowledge_gap"]

        )

        *

        candidates["difficulty_factor"]

        *

        candidates["similarity_factor"]

        *

        candidates["format_factor"]
        
        *
        candidates["difficulty_match_factor"]

    )

    candidates["legacy_recommendation_score"] = candidates["recommendation_score"]
    if "prerequisite_importance" not in candidates:
        candidates["prerequisite_importance"] = 0.0
    get_ranking_weights(ranking)
    candidates["ranking_profile"] = ranking
    contributions = [ranking_contributions(row, ranking) for _, row in candidates.iterrows()]
    candidates["recommendation_score"] = [sum(c.values()) for c in contributions]
    return candidates

# =========================================================
# PRINT ADAPTIVE LEARNING SEQUENCE
# =========================================================

def print_learning_sequence(learning_sequence):
    print("\n======================================")
    print("ADAPTIVE LEARNING SEQUENCE")
    print("======================================")

    if learning_sequence.empty:
        print("No learning sequence available.")
        return

    for index, (_, row) in enumerate(learning_sequence.iterrows(), start=1):
        print(f"\nStep {index}")
        print(f"Stage: {row['learning_stage']}")
        print(f"Content ID: {row['content_id']}")
        print(f"Title: {row['title']}")
        print(f"Topic: {row['topic']}")
        print(f"Format: {row['format']}")
        print(f"Difficulty: {int(row['difficulty'])}")


# =========================================================
# GENERATE ADAPTIVE LEARNING SEQUENCE
# =========================================================

def generate_learning_sequence(
    recommendations
):

    if recommendations.empty:
        return recommendations

    # Keep both stages focused on the highest-ranked topic.
    recommendations = recommendations[
        recommendations["topic"] == recommendations.iloc[0]["topic"]
    ]

    sequence = []

    # -----------------------------------------------------
    # Step 1: Prefer Video for concept learning
    # -----------------------------------------------------

    videos = recommendations[
        recommendations["format"] == "Video"
    ]

    practices = recommendations[
        recommendations["format"] == "Practice"
    ]

    # -----------------------------------------------------
    # Add best Video
    # -----------------------------------------------------

    if not videos.empty:

        best_video = videos.iloc[0].copy()

        best_video["learning_stage"] = (
            "Learn"
        )

        sequence.append(
            best_video
        )

    # -----------------------------------------------------
    # Add best Practice
    # -----------------------------------------------------

    if not practices.empty:

        best_practice = practices.iloc[0].copy()

        best_practice["learning_stage"] = (
            "Practice"
        )

        sequence.append(
            best_practice
        )

    # -----------------------------------------------------
    # Return adaptive sequence
    # -----------------------------------------------------

    if not sequence:
        return pd.DataFrame()

    return pd.DataFrame(sequence)

# =========================================================

# GENERATE REASON

# =========================================================

def generate_reason(row):

    mastery = row["mastery_level"]

    if mastery < 0.50:

        mastery_description = (

            "low mastery"

        )

    elif mastery < 0.70:

        mastery_description = (

            "moderate mastery"

        )

    else:

        mastery_description = (

            "strong mastery"

        )

    similarity = row[

        "content_similarity"

    ]

    if similarity >= 0.30:

        similarity_description = (

            "strongly related to the "

            "target topic"

        )

    elif similarity >= 0.15:

        similarity_description = (

            "related to the target topic"

        )

    else:

        similarity_description = (

            "loosely related to the target topic"

        )

    return (

        f"{row['topic']} has "

        f"{mastery_description} "

        f"(mastery: {mastery:.2f}). "

        f"This {row['format'].lower()} content "

        f"has difficulty "

        f"{int(row['difficulty'])}, "

        f"takes approximately "

        f"{int(row['duration_minutes'])} minutes, "

        f"is {similarity_description}, "

        f"and is suitable based on the "

        f"student's current learning readiness."

    )

# =========================================================

# GENERATE RECOMMENDATIONS

# =========================================================

def generate_recommendations(

    student_id,

    model,

    model_columns,

    content,

    mastery,

    assessments,

    engagement,

    content_engine,

    top_k=5,
    feedback=None,
    ranking="hybrid"

):
    

    get_ranking_weights(ranking)
    print(f"Ranking profile: {ranking}")
    print(

        f"\nGenerating recommendations "

        f"for {student_id}"

    )

    # -----------------------------------------------------

    # Find priority topics using readiness

    # -----------------------------------------------------

    (

        priority_topics,

        mastery_dictionary

    ) = find_priority_topics(

        mastery,

        student_id

    )

    print(

        "\nPriority Topics"

    )

    for topic in priority_topics:

        mastery_value = (

            mastery_dictionary.get(

                topic,

                0.0

            )

        )

        print(

            f"  {topic} → "

            f"mastery {mastery_value:.2f}"

        )

    # -----------------------------------------------------

    # Generate candidates

    # -----------------------------------------------------

    candidates = generate_candidates(

        content,

        priority_topics

    )

    if candidates.empty:

        print(

            "\nNo suitable recommendation "

            "candidates found."

        )

        return candidates

    # -----------------------------------------------------

    # Add student-specific features

    # -----------------------------------------------------

    candidates = add_student_features(

        candidates,

        student_id,

        mastery,

        assessments,

        engagement,
        
        content

    )

    # -----------------------------------------------------

    # ML prediction

    # -----------------------------------------------------

    candidates = predict_content_scores(

        model,

        model_columns,

        candidates

    )

    # -----------------------------------------------------

    # Content representation

    # -----------------------------------------------------

    candidates = add_content_similarity(

        candidates,

        content_engine

    )

    # -----------------------------------------------------

    # Recommendation ranking

    # -----------------------------------------------------

    readiness_engine = ReadinessEngine(mastery=mastery)
    priority_lookup = {
        item["topic"]: item
        for item in readiness_engine.get_priority_topics(student_id)
    }
    # Saturate at two distinct blocked topics (fixed, not batch-relative).
    candidates["prerequisite_importance"] = candidates["topic"].map(
        lambda topic: min(1.0, len(set(priority_lookup.get(topic, {}).get("blocks") or [])) / 2.0)
    )
    candidates = calculate_recommendation_score(

        candidates, ranking=ranking

    )

    # -----------------------------------------------------

    # Sort

    # -----------------------------------------------------

    candidates = candidates.sort_values(

        by=["recommendation_score", "content_id"],

        ascending=[False, True]

    )

    # -----------------------------------------------------

    # Top-K

    # -----------------------------------------------------

    recommendations = candidates.head(

        top_k

    ).copy()
    
    # -----------------------------------------------------
    # Generate adaptive learning sequence
    # -----------------------------------------------------

    learning_sequence = generate_learning_sequence(candidates)
    print_learning_sequence(learning_sequence)

    # -----------------------------------------------------

    # Explanation

    # -----------------------------------------------------

    recommendations["reason"] = (

        recommendations.apply(

            generate_reason,

            axis=1

        )

    )

    # Structured explanations use the same mastery snapshot as ranking.
    explanation_engine = ExplanationEngine(ranking=ranking)
    details = []
    for _, row in recommendations.iterrows():
        topic = row["topic"]
        priority = priority_lookup.get(topic, {})
        reason = priority.get("reason", "Topic priority information unavailable.")
        if priority.get("blocks"):
            reason += "; blocks: " + ", ".join(priority["blocks"])
        details.append(explanation_engine.generate_explanation(
            content=row,
            readiness=readiness_engine.calculate_readiness(topic, mastery_dictionary),
            priority_reason=reason,
            feedback=feedback
        ))
    recommendations["structured_explanation"] = details

    return recommendations


def print_best_explanation(recommendations):
    if not recommendations.empty:
        ExplanationEngine().print_explanation(
            recommendations.iloc[0]["structured_explanation"]
        )

# =========================================================

# PRINT RECOMMENDATIONS

# =========================================================

def print_recommendations(

    recommendations

):

    print(

        "\n======================================"

    )

    print(

        "TOP-K ML + READINESS + CONTENT "

        "RECOMMENDATIONS"

    )

    print(

        "======================================"

    )

    if recommendations.empty:

        print(

            "No recommendations available."

        )

        return

    for index, (_, row) in enumerate(

        recommendations.iterrows(),

        start=1

    ):

        print(

            f"\nRank {index}"

        )

        print(

            f"Content ID: "

            f"{row['content_id']}"

        )

        print(

            f"Title: "

            f"{row['title']}"

        )

        print(

            f"Topic: "

            f"{row['topic']}"

        )

        print(

            f"Subtopic: "

            f"{row['subtopic']}"

        )

        print(

            f"Difficulty: "

            f"{int(row['difficulty'])}"

        )

        print(

            f"Format: "

            f"{row['format']}"

        )

        print(

            f"Duration: "

            f"{int(row['duration_minutes'])} "

            f"minutes"

        )

        print(

            f"Mastery: "

            f"{row['mastery_level']:.3f}"

        )

        print(

            f"Predicted Score: "

            f"{row['predicted_score']:.2f}"

        )

        print(

            f"Content Similarity: "

            f"{row['content_similarity']:.3f}"

        )

        print(

            f"Format Preference: "

            f"{row['format_preference']:.3f}"

        )
        
        print(
            f"Difficulty Match: "
            
            f"{row['difficulty_match']:.3f}"
            
        )

        print(

            f"Recommendation Score: "

            f"{row['recommendation_score']:.2f}"

        )

        print(

            f"Reason: "

            f"{row['reason']}"

        )

# =========================================================

# MAIN

# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true",
                        help="Compare original and updated demo mastery")
    parser.add_argument("--retrain", action="store_true",
                        help="Force model retraining and replace saved model")
    parser.add_argument("--ranking", choices=["hybrid", "optimized"], default="hybrid",
                        help="Recommendation ranking profile")
    args = parser.parse_args()
    demo_mastery = None
    if args.compare:
        demo_path = os.path.join(DATA_PATH, "topic_mastery_demo.csv")
        if not os.path.isfile(demo_path):
            parser.error("Run python feedback/mastery_updater.py first.")
        demo_mastery = pd.read_csv(demo_path)


    # -----------------------------------------------------

    # Load datasets

    # -----------------------------------------------------

    (

        students,

        content,

        assessments,

        engagement,

        mastery

    ) = load_data()

    # -----------------------------------------------------

    # Initialize content representation engine

    # -----------------------------------------------------

    content_engine = (

        ContentRepresentation()

    )

    content_engine.fit(

        content

    )

    print(

        "Content representation engine "

        "initialized successfully!"

    )

    # -----------------------------------------------------

    # Prepare training data

    # -----------------------------------------------------

    model, model_columns = load_or_train_model(
        assessments, content, engagement, mastery, retrain=args.retrain
    )

    # -----------------------------------------------------

    # Demo student

    # -----------------------------------------------------

    student_id = "S001"

    if args.compare:
        print("\n========== BEFORE ASSESSMENT ==========")

    # -----------------------------------------------------

    # Generate recommendations

    # -----------------------------------------------------

    recommendations = (

        generate_recommendations(

            student_id=student_id,

            model=model,

            model_columns=model_columns,

            content=content,

            mastery=mastery,

            assessments=assessments,

            engagement=engagement,

            content_engine=content_engine,

            top_k=5,
            ranking=args.ranking

        )

    )

    # -----------------------------------------------------

    # Print recommendations

    # -----------------------------------------------------

    print_recommendations(

        recommendations

    )

    # -----------------------------------------------------

    # Final recommendation

    # -----------------------------------------------------

    if not recommendations.empty:

        best = recommendations.iloc[0]

        print(

            "\n======================================"

        )

        print(

            "FINAL RECOMMENDATION"

        )

        print(

            "======================================"

        )

        print(

            f"Content ID: "

            f"{best['content_id']}"

        )

        print(

            f"Title: "

            f"{best['title']}"

        )

        print(

            f"Topic: "

            f"{best['topic']}"

        )

        print(

            f"Subtopic: "

            f"{best['subtopic']}"

        )

        print(

            f"Difficulty: "

            f"{int(best['difficulty'])}"

        )

        print(

            f"Format: "

            f"{best['format']}"

        )

        print(

            f"Current Mastery: "

            f"{best['mastery_level']:.3f}"

        )

        print(

            f"Predicted Score: "

            f"{best['predicted_score']:.2f}"

        )

        print(

            f"Content Similarity: "

            f"{best['content_similarity']:.3f}"

        )

        print(

            f"Format Preference: "

            f"{best['format_preference']:.3f}"

        )

        print(

            f"Recommendation Score: "

            f"{best['recommendation_score']:.2f}"

        )

        print(

            f"Reason: "

            f"{best['reason']}"

        )

    print_best_explanation(recommendations)

    if args.compare:
        print("\n========== AFTER ASSESSMENT ==========")
        before = ReadinessEngine(mastery=mastery).get_student_mastery(student_id)
        after = ReadinessEngine(mastery=demo_mastery).get_student_mastery(student_id)
        changes = []
        for topic in sorted(before.keys() & after.keys()):
            if before[topic] != after[topic]:
                print(f"{topic}: {before[topic]:.4f} -> {after[topic]:.4f}")
                changes.append({"topic": topic, "previous_mastery": before[topic],
                                "updated_mastery": after[topic]})
        # The explanation module accepts one feedback event. Only infer it
        # when the demo snapshots show exactly one changed topic.
        feedback = changes[0] if len(changes) == 1 else None

        updated = generate_recommendations(
            student_id=student_id,
            model=model,
            model_columns=model_columns,
            content=content,
            mastery=demo_mastery,
            assessments=assessments,
            engagement=engagement,
            content_engine=content_engine,
            top_k=5,
            feedback=feedback,
            ranking=args.ranking
        )
        print_recommendations(updated)
        print_best_explanation(updated)
        print("\n========== RECOMMENDATION COMPARISON ==========")
        for label, frame in [("Before", recommendations), ("After", updated)]:
            if frame.empty:
                print(f"{label}: No recommendations")
            else:
                best = frame.iloc[0]
                print(f"{label}: {best['content_id']} - {best['title']} ({best['topic']})")
        print("Original mastery dataset unchanged.")


# =========================================================

# RUN

# =========================================================

if __name__ == "__main__":

    main()