# LEARNOVA - WEIGHTED EXPLAINABILITY ENGINE
import math

RANKING_WEIGHTS = {
    "knowledge_gap": 30.0,
    "predicted_performance": 20.0,
    "prerequisite_importance": 15.0,
    "difficulty_match": 15.0,
    "content_relevance": 10.0,
    "format_preference": 10.0,
}


RANKING_PROFILES = {
    "hybrid": dict(RANKING_WEIGHTS),
    "optimized": dict(zip(RANKING_WEIGHTS, [70.0, 30.0, 0.0, 0.0, 0.0, 0.0])),
}


def get_ranking_weights(ranking="hybrid"):
    if ranking not in RANKING_PROFILES:
        raise ValueError(f"Unknown ranking profile: {ranking}")
    return dict(RANKING_PROFILES[ranking])


def unit(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Ranking inputs must be finite")
    return min(1.0, max(0.0, value))


def ranking_contributions(content, ranking="hybrid"):
    weights = get_ranking_weights(ranking)
    values = {
        "knowledge_gap": 1 - unit(content["mastery_level"]),
        "predicted_performance": unit(content["predicted_score"] / 100),
        "prerequisite_importance": unit(content.get("prerequisite_importance", 0)),
        "difficulty_match": unit(content["difficulty_match"]),
        "content_relevance": unit(content["content_similarity"]),
        "format_preference": unit(content["format_preference"]),
    }
    return {key: 100 * weight / sum(weights.values()) * values[key]
            for key, weight in weights.items()}


class ExplanationEngine:
    def __init__(self, mastery_threshold=0.60, ranking="hybrid"):
        self.ranking = ranking
        self.weights = get_ranking_weights(ranking)
        self.mastery_threshold = mastery_threshold

    def generate_explanation(self, content, readiness=None,
                             priority_reason=None, feedback=None):
        mastery = float(content["mastery_level"])
        topic = content["topic"]
        preference = float(content["format_preference"])
        match = float(content["difficulty_match"])
        similarity = float(content["content_similarity"])
        predicted = float(content["predicted_score"])
        status = "below" if mastery < self.mastery_threshold else "at or above"
        explanations = {
            "knowledge_gap": f"{topic} mastery is {mastery:.2%}, {status} the {self.mastery_threshold:.0%} threshold.",
            "topic_priority": priority_reason or "Topic priority information unavailable.",
            "readiness": "Readiness information unavailable.",
            "format_preference": f"{content['format']} accounts for {preference:.2%} of weighted format engagement (zero may indicate missing history).",
            "difficulty": f"Difficulty level {int(content['difficulty'])}; difficulty match: {match:.2%}.",
            "content_relevance": f"TF-IDF similarity with the target topic is {similarity:.3f}.",
            "ml_prediction": f"The Random Forest model predicts {predicted:.2f} out of 100.",
            "duration": f"Estimated learning duration: {int(content['duration_minutes'])} minutes.",
            "adaptive_progression": "No recent assessment feedback supplied.",
            "prerequisite_importance": f"Prerequisite importance: {float(content.get('prerequisite_importance', 0)):.2%} (one blocked topic = 50%, two or more = 100%).",
        }
        if readiness is not None:
            status = "All direct prerequisite requirements are satisfied." if readiness["ready"] else "Some prerequisite requirements are not satisfied."
            explanations["readiness"] = f"{status} Readiness score: {float(readiness['readiness_score']):.2%}."
        if feedback is not None:
            explanations["adaptive_progression"] = (
                f"Following the latest assessment, {feedback['topic']} mastery changed "
                f"from {float(feedback['previous_mastery']):.2%} to {float(feedback['updated_mastery']):.2%}. "
                "Recommendations can be re-evaluated using the updated mastery."
            )
        factors = ranking_contributions(content, self.ranking)
        score = float(content["recommendation_score"])
        if not math.isclose(sum(factors.values()), score, abs_tol=1e-8):
            raise ValueError("Ranking explanation does not match recommendation score")
        return {"content_id": content["content_id"], "title": content["title"],
                "topic": topic, "recommendation_score": score,
                "explanations": explanations, "ranking_factors": factors,
                "ranking_weights": dict(self.weights), "ranking_profile": self.ranking}

    def print_explanation(self, result):
        print("\n======================================")
        print("ENHANCED RECOMMENDATION EXPLANATION")
        print("======================================")
        for key in ("content_id", "title", "topic"):
            print(f"{key.replace('_', ' ').title()}: {result[key]}")
        for key, value in result["explanations"].items():
            print(f"\n{key.replace('_', ' ').title()}:\n{value}")
        print(f"\nRanking profile: {result.get('ranking_profile', 'hybrid')}")
        print("Zero-weight factors are descriptive only, not ranking contributions.")
        print("\nWEIGHTED RANKING CONTRIBUTIONS (POINTS)")
        for key, value in result["ranking_factors"].items():
            print(f"{key.replace('_', ' ').title()}: {value:.4f}")
        print(f"\nFinal Recommendation Score: {result['recommendation_score']:.2f} / 100")


if __name__ == "__main__":
    sample = {"content_id": "C046", "title": "Two Pointers Practice",
              "topic": "Algorithms", "format": "Practice", "mastery_level": .557,
              "format_preference": .567, "difficulty": 1, "difficulty_match": .75,
              "content_similarity": .342, "predicted_score": 64.84,
              "duration_minutes": 30, "prerequisite_importance": 0.0}
    sample["recommendation_score"] = sum(ranking_contributions(sample).values())
    engine = ExplanationEngine()
    engine.print_explanation(engine.generate_explanation(sample,
        readiness={"ready": True, "readiness_score": .6085},
        priority_reason="Knowledge gap",
        feedback={"topic": "Functions", "previous_mastery": .505, "updated_mastery": .6085}))
