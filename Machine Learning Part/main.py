import pandas as pd

data = pd.read_csv("data/student_assessments.csv")

def get_mastery_status(score):
    if score >= 80:
        return "Strong"
    elif score >= 60:
        return "Moderate"
    else:
        return "Weak"

data["mastery_status"] = data["score"].apply(get_mastery_status)
data["knowledge_gap"] = data["mastery_status"] != "Strong"

print(data)

student_id = "S001"

student_gaps = data[
    (data["student_id"] == student_id) &
    (data["knowledge_gap"] == True)
]

print("\nKnowledge gaps for", student_id)
print(student_gaps[["topic", "score", "mastery_status"]])

prerequisites = pd.read_csv("data/prerequisites.csv")

print("\nPrerequisites")
print(prerequisites)

def check_readiness(topic, student_id):
    prerequisite_row = prerequisites[
        prerequisites["topic"] == topic
    ]

    if prerequisite_row.empty:
        return True

    prerequisite = prerequisite_row.iloc[0]["prerequisite"]

    mastery_row = data[
        (data["student_id"] == student_id) &
        (data["topic"] == prerequisite)
    ]

    if mastery_row.empty:
        return False

    mastery_status = mastery_row.iloc[0]["mastery_status"]

    return mastery_status == "Strong"

student_gaps["ready_to_learn"] = student_gaps["topic"].apply(
    lambda topic: check_readiness(topic, student_id)
)

print("\nReadiness for", student_id)
print(student_gaps[["topic", "mastery_status", "ready_to_learn"]])
content = pd.read_csv("data/content_catalog.csv")

print("\nContent Catalog")
print(content)
candidate_content = content[
    content["topic"].isin(student_gaps["topic"])
]

print("\nCandidate Content")
print(candidate_content[
    ["content_id", "title", "topic", "difficulty", "content_type"]
])
candidate_content = candidate_content.copy()

candidate_content["mastery_score"] = candidate_content["topic"].map(
    student_gaps.set_index("topic")["score"]
)

candidate_content["priority_score"] = (
    100 - candidate_content["mastery_score"]
)

print("\nRanked Candidates")
print(
    candidate_content[
        ["content_id", "title", "topic", "mastery_score", "priority_score"]
    ]
)
candidate_content = candidate_content.sort_values(
    by="priority_score",
    ascending=False
)

print("\nFinal Ranking")
print(
    candidate_content[
        ["content_id", "title", "topic", "mastery_score", "priority_score"]
    ]
)
top_recommendation = candidate_content.iloc[0]

topic = top_recommendation["topic"]
title = top_recommendation["title"]
mastery = top_recommendation["mastery_score"]

reason = (
    f"Your mastery in {topic} is {mastery}%, "
    f"making it your highest-priority knowledge gap."
)

print("\nRecommended Content")
print("Title:", title)
print("Topic:", topic)
print("Mastery:", mastery)
print("Reason:", reason)