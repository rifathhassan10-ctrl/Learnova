import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data"

TOP_K_PRECISION = 5
TOP_K_RECALL = 5
TOP_K_NDCG = 10

# Percentage of interaction history used for training/history.
# Remaining interactions become the temporal holdout.
HISTORY_RATIO = 0.70


# ============================================================
# 1. LOAD DATA
# ============================================================

content = pd.read_csv(
    f"{DATA_PATH}/content_catalog.csv"
)

engagement = pd.read_csv(
    f"{DATA_PATH}/engagement_logs.csv"
)

mastery = pd.read_csv(
    f"{DATA_PATH}/topic_mastery.csv"
)

print("PS4 evaluation datasets loaded successfully!")

print()
print("Evaluation type:")
print("Synthetic temporal holdout evaluation")


# ============================================================
# 2. PREPARE ENGAGEMENT DATA
# ============================================================

engagement["timestamp"] = pd.to_datetime(
    engagement["timestamp"],
    errors="coerce"
)

engagement = engagement.dropna(
    subset=["student_id", "content_id", "timestamp"]
)

engagement["event_type"] = (
    engagement["event_type"]
    .astype(str)
    .str.lower()
    .str.strip()
)

engagement = engagement.sort_values(
    by=["student_id", "timestamp"]
).reset_index(drop=True)


# ============================================================
# 3. KEEP ONLY RELEVANT LEARNING EVENTS
# ============================================================
#
# We use completed content as the ground-truth signal.
#
# started / paused / revisited events are useful for engagement,
# but completion is the clearest positive learning interaction
# available in this synthetic dataset.
#

completed = engagement[
    engagement["event_type"] == "completed"
].copy()


# ============================================================
# 4. TEMPORAL TRAIN / HOLDOUT SPLIT
# ============================================================
#
# For every student:
#
# Earlier completed content
#          ↓
#       HISTORY
#          ↓
# Recommendation
#          ↓
# Later completed content
#          ↓
#       GROUND TRUTH
#
# This prevents comparing recommendations against the exact
# same interactions used to create the recommendation history.
# ============================================================

student_history = {}
student_ground_truth = {}

eligible_students = []

for student_id, student_data in completed.groupby(
    "student_id"
):

    student_data = student_data.sort_values(
        "timestamp"
    )

    # Remove duplicate completion of the same content.
    # Keep the first completion.
    student_data = student_data.drop_duplicates(
        subset=["content_id"],
        keep="first"
    )

    number_of_items = len(student_data)

    # Need at least 2 different completed items
    # to create history + holdout.
    if number_of_items < 2:
        continue

    split_index = int(
        number_of_items * HISTORY_RATIO
    )

    # Ensure at least one item remains in both sets.
    split_index = max(
        1,
        min(
            split_index,
            number_of_items - 1
        )
    )

    history = student_data.iloc[
        :split_index
    ]

    holdout = student_data.iloc[
        split_index:
    ]

    if len(history) == 0 or len(holdout) == 0:
        continue

    student_history[student_id] = history
    student_ground_truth[student_id] = set(
        holdout["content_id"]
    )

    eligible_students.append(
        student_id
    )


print()
print("======================================")
print("TEMPORAL DATA SPLIT")
print("======================================")

print(
    "Eligible students:",
    len(eligible_students)
)

print(
    "History ratio:",
    f"{HISTORY_RATIO * 100:.0f}%"
)

print(
    "Holdout ratio:",
    f"{(1 - HISTORY_RATIO) * 100:.0f}%"
)


# ============================================================
# 5. PREPARE CONTENT DATA
# ============================================================

content["difficulty"] = pd.to_numeric(
    content["difficulty"],
    errors="coerce"
).fillna(1)

content["duration_minutes"] = pd.to_numeric(
    content["duration_minutes"],
    errors="coerce"
).fillna(
    content["duration_minutes"].median()
)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def min_max_normalize(series):

    series = pd.Series(
        series,
        dtype=float
    )

    minimum = series.min()
    maximum = series.max()

    if pd.isna(minimum) or pd.isna(maximum):
        return pd.Series(
            0.0,
            index=series.index
        )

    if maximum == minimum:
        return pd.Series(
            1.0,
            index=series.index
        )

    return (
        (series - minimum)
        / (maximum - minimum)
    )


# ============================================================
# 7. PERSONALIZED DEVELOPMENT RANKING
# ============================================================
#
# This ranking uses ONLY information available in the student's
# earlier history.
#
# Signals:
#
# 1. Topic affinity
# 2. Global popularity from history
# 3. Difficulty suitability
#
# It deliberately excludes future holdout interactions.
#
# This is an evaluation/development ranking harness.
# Your existing Random Forest model remains unchanged.
# ============================================================

def generate_temporal_recommendations(
    student_id,
    history,
    top_k=10
):

    history_content_ids = set(
        history["content_id"]
    )

    # --------------------------------------------------------
    # Topic preferences from previous history
    # --------------------------------------------------------

    history_with_content = history.merge(
        content[
            [
                "content_id",
                "topic"
            ]
        ],
        on="content_id",
        how="left"
    )

    topic_counts = (
        history_with_content["topic"]
        .value_counts()
    )

    # --------------------------------------------------------
    # Global popularity using ONLY historical interactions
    # --------------------------------------------------------

    historical_popularity = (
        history["content_id"]
        .value_counts()
    )

    # --------------------------------------------------------
    # Candidate content
    # --------------------------------------------------------

    candidates = content[
        ~content["content_id"].isin(
            history_content_ids
        )
    ].copy()

    if candidates.empty:
        return []

    # --------------------------------------------------------
    # Topic affinity
    # --------------------------------------------------------

    candidates["topic_affinity"] = (
        candidates["topic"]
        .map(topic_counts)
        .fillna(0)
    )

    candidates["topic_affinity"] = min_max_normalize(
        candidates["topic_affinity"]
    )

    # --------------------------------------------------------
    # Historical popularity
    # --------------------------------------------------------

    candidates["historical_popularity"] = (
        candidates["content_id"]
        .map(historical_popularity)
        .fillna(0)
    )

    candidates["popularity_score"] = min_max_normalize(
        candidates["historical_popularity"]
    )

    # --------------------------------------------------------
    # Difficulty score
    # --------------------------------------------------------
    #
    # Lower difficulty gets a slightly higher score.
    # This avoids aggressively recommending difficult material
    # when we do not yet have enough history.
    #

    max_difficulty = max(
        candidates["difficulty"].max(),
        1
    )

    candidates["difficulty_score"] = (
        1
        - (
            (candidates["difficulty"] - 1)
            / max(
                max_difficulty - 1,
                1
            )
        )
    )

    # --------------------------------------------------------
    # Final personalized score
    # --------------------------------------------------------

    candidates["recommendation_score"] = (
        candidates["topic_affinity"] * 0.50
        + candidates["popularity_score"] * 0.30
        + candidates["difficulty_score"] * 0.20
    )

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    candidates = candidates.sort_values(
        by=[
            "recommendation_score",
            "content_id"
        ],
        ascending=[
            False,
            True
        ]
    )

    return candidates[
        "content_id"
    ].head(top_k).tolist()


# ============================================================
# 8. POPULARITY BASELINE
# ============================================================
#
# Baseline recommendation:
#
# Recommend the most frequently completed content
# using ONLY the historical data.
#
# This is the comparison baseline.
# ============================================================

def generate_popularity_recommendations(
    history,
    top_k=10
):

    history_content_ids = set(
        history["content_id"]
    )

    popularity = (
        history["content_id"]
        .value_counts()
    )

    popularity = popularity.reset_index()

    popularity.columns = [
        "content_id",
        "count"
    ]

    popularity = popularity[
        ~popularity["content_id"].isin(
            history_content_ids
        )
    ]

    return popularity[
        "content_id"
    ].head(top_k).tolist()


# ============================================================
# 9. METRICS
# ============================================================

def precision_at_k(
    recommendations,
    relevant,
    k
):

    recommendations = recommendations[:k]

    if len(recommendations) == 0:
        return 0.0

    hits = sum(
        1
        for item in recommendations
        if item in relevant
    )

    return hits / len(recommendations)


def recall_at_k(
    recommendations,
    relevant,
    k
):

    if len(relevant) == 0:
        return 0.0

    recommendations = recommendations[:k]

    hits = sum(
        1
        for item in recommendations
        if item in relevant
    )

    return hits / len(relevant)


def ndcg_at_k(
    recommendations,
    relevant,
    k
):

    recommendations = recommendations[:k]

    dcg = 0.0

    for position, item in enumerate(
        recommendations
    ):

        if item in relevant:

            rank = position + 1

            dcg += (
                1
                / np.log2(rank + 1)
            )

    ideal_relevant_count = min(
        len(relevant),
        k
    )

    if ideal_relevant_count == 0:
        return 0.0

    idcg = 0.0

    for position in range(
        ideal_relevant_count
    ):

        rank = position + 1

        idcg += (
            1
            / np.log2(rank + 1)
        )

    return dcg / idcg


# ============================================================
# 10. EVALUATE ALL STUDENTS
# ============================================================

ml_precision_scores = []
ml_recall_scores = []
ml_ndcg_scores = []

baseline_precision_scores = []
baseline_recall_scores = []
baseline_ndcg_scores = []


student_results = []


print()
print("======================================")
print("PS4 TEMPORAL EVALUATION")
print("======================================")


for student_id in eligible_students:

    history = student_history[
        student_id
    ]

    relevant = student_ground_truth[
        student_id
    ]

    # --------------------------------------------------------
    # ML-style personalized recommendations
    # --------------------------------------------------------

    ml_recommendations = (
        generate_temporal_recommendations(
            student_id,
            history,
            top_k=TOP_K_NDCG
        )
    )

    # --------------------------------------------------------
    # Popularity baseline
    # --------------------------------------------------------

    baseline_recommendations = (
        generate_popularity_recommendations(
            history,
            top_k=TOP_K_NDCG
        )
    )

    # --------------------------------------------------------
    # ML metrics
    # --------------------------------------------------------

    ml_p5 = precision_at_k(
        ml_recommendations,
        relevant,
        TOP_K_PRECISION
    )

    ml_r5 = recall_at_k(
        ml_recommendations,
        relevant,
        TOP_K_RECALL
    )

    ml_n10 = ndcg_at_k(
        ml_recommendations,
        relevant,
        TOP_K_NDCG
    )

    # --------------------------------------------------------
    # Baseline metrics
    # --------------------------------------------------------

    baseline_p5 = precision_at_k(
        baseline_recommendations,
        relevant,
        TOP_K_PRECISION
    )

    baseline_r5 = recall_at_k(
        baseline_recommendations,
        relevant,
        TOP_K_RECALL
    )

    baseline_n10 = ndcg_at_k(
        baseline_recommendations,
        relevant,
        TOP_K_NDCG
    )

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    ml_precision_scores.append(
        ml_p5
    )

    ml_recall_scores.append(
        ml_r5
    )

    ml_ndcg_scores.append(
        ml_n10
    )

    baseline_precision_scores.append(
        baseline_p5
    )

    baseline_recall_scores.append(
        baseline_r5
    )

    baseline_ndcg_scores.append(
        baseline_n10
    )

    student_results.append(
        {
            "student_id": student_id,
            "history_size": len(history),
            "ground_truth_size": len(relevant),
            "ml_precision_at_5": ml_p5,
            "ml_recall_at_5": ml_r5,
            "ml_ndcg_at_10": ml_n10,
            "baseline_precision_at_5": baseline_p5,
            "baseline_recall_at_5": baseline_r5,
            "baseline_ndcg_at_10": baseline_n10
        }
    )


# ============================================================
# 11. CALCULATE AVERAGES
# ============================================================

if len(student_results) == 0:

    print()
    print(
        "No eligible students were available "
        "for temporal evaluation."
    )

else:

    ml_precision = np.mean(
        ml_precision_scores
    )

    ml_recall = np.mean(
        ml_recall_scores
    )

    ml_ndcg = np.mean(
        ml_ndcg_scores
    )

    baseline_precision = np.mean(
        baseline_precision_scores
    )

    baseline_recall = np.mean(
        baseline_recall_scores
    )

    baseline_ndcg = np.mean(
        baseline_ndcg_scores
    )


    # ========================================================
    # 12. ML RESULTS
    # ========================================================

    print()
    print("--------------------------------------")
    print("PERSONALIZED DEVELOPMENT RANKING")
    print("--------------------------------------")

    print(
        f"Precision@5 : {ml_precision:.4f}"
    )

    print(
        f"Recall@5    : {ml_recall:.4f}"
    )

    print(
        f"NDCG@10     : {ml_ndcg:.4f}"
    )


    # ========================================================
    # 13. BASELINE RESULTS
    # ========================================================

    print()
    print("--------------------------------------")
    print("POPULARITY BASELINE")
    print("--------------------------------------")

    print(
        f"Precision@5 : {baseline_precision:.4f}"
    )

    print(
        f"Recall@5    : {baseline_recall:.4f}"
    )

    print(
        f"NDCG@10     : {baseline_ndcg:.4f}"
    )


    # ========================================================
    # 14. COMPARISON
    # ========================================================

    print()
    print("======================================")
    print("PERSONALIZED VS POPULARITY")
    print("======================================")

    print(
        f"Precision@5 : "
        f"{ml_precision:.4f} vs "
        f"{baseline_precision:.4f}"
    )

    print(
        f"Recall@5    : "
        f"{ml_recall:.4f} vs "
        f"{baseline_recall:.4f}"
    )

    print(
        f"NDCG@10     : "
        f"{ml_ndcg:.4f} vs "
        f"{baseline_ndcg:.4f}"
    )


    # ========================================================
    # 15. SAMPLE STUDENT
    # ========================================================

    sample_student = "S001"

    if sample_student in student_history:

        history = student_history[
            sample_student
        ]

        relevant = student_ground_truth[
            sample_student
        ]

        recommendations = (
            generate_temporal_recommendations(
                sample_student,
                history,
                top_k=TOP_K_NDCG
            )
        )

        print()
        print("======================================")
        print(
            f"SAMPLE TEMPORAL EVALUATION: "
            f"{sample_student}"
        )
        print("======================================")

        print()
        print("Earlier completed content")
        print("(used as recommendation history):")

        for content_id in history[
            "content_id"
        ]:

            print(
                " ",
                content_id
            )

        print()
        print("Later completed content")
        print("(ground truth):")

        for content_id in sorted(
            relevant
        ):

            print(
                " ",
                content_id
            )

        print()
        print("Recommended content:")

        for rank, content_id in enumerate(
            recommendations,
            start=1
        ):

            print(
                f" {rank}. {content_id}"
            )

        sample_p5 = precision_at_k(
            recommendations,
            relevant,
            5
        )

        sample_r5 = recall_at_k(
            recommendations,
            relevant,
            5
        )

        sample_n10 = ndcg_at_k(
            recommendations,
            relevant,
            10
        )

        print()
        print(
            f"Precision@5 : {sample_p5:.4f}"
        )

        print(
            f"Recall@5    : {sample_r5:.4f}"
        )

        print(
            f"NDCG@10     : {sample_n10:.4f}"
        )


    # ========================================================
    # 16. STUDENT-BY-STUDENT RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        student_results
    )

    print()
    print("======================================")
    print("STUDENT-LEVEL SUMMARY")
    print("======================================")

    print(
        results_df[
            [
                "student_id",
                "history_size",
                "ground_truth_size",
                "ml_precision_at_5",
                "ml_recall_at_5",
                "ml_ndcg_at_10"
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# 17. FINAL MESSAGE
# ============================================================

print()
print("======================================")
print("TEMPORAL EVALUATION COMPLETE")
print("======================================")

print()
print(
    "Note: This is a synthetic development "
    "evaluation using temporal holdout data."
)

print(
    "The official hackathon evaluation should "
    "use the organizer-provided held-out "
    "interaction data."
)