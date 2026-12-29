
# =========================================================
# LEARNOVA - ENHANCED EXPLAINABILITY ENGINE
# =========================================================

class ExplanationEngine:

    def __init__(self, mastery_threshold=0.60):

        self.mastery_threshold = mastery_threshold

    # =====================================================
    # GENERATE STRUCTURED EXPLANATION
    # =====================================================

    def generate_explanation(
        self,
        content,
        readiness=None,
        priority_reason=None,
        feedback=None
    ):

        mastery = float(content["mastery_level"])
        topic = content["topic"]
        content_format = content["format"]

        preference = float(content["format_preference"])
        difficulty_match = float(content["difficulty_match"])
        similarity = float(content["content_similarity"])
        predicted_score = float(content["predicted_score"])

        explanations = {}

        # -------------------------------------------------
        # 1. KNOWLEDGE GAP
        # -------------------------------------------------

        if mastery < self.mastery_threshold:

            explanations["knowledge_gap"] = (
                f"{topic} mastery is {mastery:.2%}, "
                f"below the required threshold of "
                f"{self.mastery_threshold:.0%}."
            )

        else:

            explanations["knowledge_gap"] = (
                f"{topic} mastery is {mastery:.2%}, "
                "which satisfies the mastery threshold."
            )

        # -------------------------------------------------
        # 2. TOPIC PRIORITY
        # -------------------------------------------------

        explanations["topic_priority"] = (
            priority_reason
            if priority_reason
            else "Topic priority information unavailable."
        )

        # -------------------------------------------------
        # 3. PREREQUISITE READINESS
        # -------------------------------------------------

        if readiness is not None:

            readiness_score = float(
                readiness["readiness_score"]
            )

            if readiness["ready"]:

                explanations["readiness"] = (
                    "All direct prerequisite requirements "
                    f"are satisfied. Readiness score: "
                    f"{readiness_score:.2%}."
                )

            else:

                explanations["readiness"] = (
                    "Some prerequisite requirements "
                    "are not satisfied. "
                    f"Readiness score: {readiness_score:.2%}."
                )

        else:

            explanations["readiness"] = (
                "Readiness information unavailable."
            )

        # -------------------------------------------------
        # 4. LEARNING FORMAT PREFERENCE
        # -------------------------------------------------

        explanations["format_preference"] = (
            f"{content_format} accounts for "
            f"{preference:.2%} of the student's "
            "weighted format engagement."
        )

        # -------------------------------------------------
        # 5. DIFFICULTY SUITABILITY
        # -------------------------------------------------

        if difficulty_match >= 0.75:

            difficulty_status = "well matched"

        elif difficulty_match >= 0.50:

            difficulty_status = "moderately matched"

        else:

            difficulty_status = "poorly matched"

        explanations["difficulty"] = (
            f"Difficulty level {int(content['difficulty'])} "
            f"is {difficulty_status} to current mastery. "
            f"Difficulty match: {difficulty_match:.2%}."
        )

        # -------------------------------------------------
        # 6. CONTENT RELEVANCE
        # -------------------------------------------------

        explanations["content_relevance"] = (
            f"TF-IDF similarity with the target topic "
            f"is {similarity:.3f}."
        )

        # -------------------------------------------------
        # 7. MACHINE LEARNING PREDICTION
        # -------------------------------------------------

        explanations["ml_prediction"] = (
            f"The Random Forest model predicts an "
            f"assessment score of {predicted_score:.2f} "
            "out of 100."
        )

        # -------------------------------------------------
        # 8. LEARNING DURATION
        # -------------------------------------------------

        explanations["duration"] = (
            f"Estimated learning duration: "
            f"{int(content['duration_minutes'])} minutes."
        )

        # -------------------------------------------------
        # 9. ADAPTIVE PROGRESSION
        # -------------------------------------------------

        if feedback is not None:

            previous = float(feedback["previous_mastery"])
            updated = float(feedback["updated_mastery"])

            explanations["adaptive_progression"] = (
                f"Following the latest assessment, "
                f"{feedback['topic']} mastery changed "
                f"from {previous:.2%} to {updated:.2%}. "
                "Recommendations can be re-evaluated "
                "using the updated mastery."
            )

        else:

            explanations["adaptive_progression"] = (
                "No recent assessment feedback supplied."
            )

        # -------------------------------------------------
        # 10. RANKING FACTORS
        # -------------------------------------------------

        ranking_factors = {
            "predicted_score": predicted_score,
            "knowledge_gap_factor": 2 - mastery,
            "difficulty_factor": float(
                content["difficulty_factor"]
            ),
            "similarity_factor": 1 + similarity,
            "format_factor": 1 + preference,
            "difficulty_match_factor": (
                0.75 + 0.50 * difficulty_match
            )
        }

        # -------------------------------------------------
        # FINAL STRUCTURED RESPONSE
        # -------------------------------------------------

        return {
            "content_id": content["content_id"],
            "title": content["title"],
            "topic": topic,
            "recommendation_score": float(
                content["recommendation_score"]
            ),
            "explanations": explanations,
            "ranking_factors": ranking_factors
        }

    # =====================================================
    # PRINT EXPLANATION
    # =====================================================

    def print_explanation(self, result):

        print("\n======================================")
        print("ENHANCED RECOMMENDATION EXPLANATION")
        print("======================================")

        print(f"Content ID: {result['content_id']}")
        print(f"Title: {result['title']}")
        print(f"Topic: {result['topic']}")

        for key, value in result["explanations"].items():

            heading = key.replace("_", " ").title()

            print(f"\n{heading}:")
            print(value)

        print("\n======================================")
        print("RECOMMENDATION RANKING FACTORS")
        print("======================================")

        for key, value in result["ranking_factors"].items():

            heading = key.replace("_", " ").title()

            print(f"{heading}: {value:.4f}")

        print(
            f"\nFinal Recommendation Score: "
            f"{result['recommendation_score']:.2f}"
        )


# =========================================================
# STANDALONE TEST
# =========================================================

if __name__ == "__main__":

    engine = ExplanationEngine()

    # Example from our dynamic recommendation output

    sample_content = {
        "content_id": "C046",
        "title": "Two Pointers Practice",
        "topic": "Algorithms",
        "format": "Practice",
        "mastery_level": 0.557,
        "format_preference": 0.567,
        "difficulty": 1,
        "difficulty_match": 0.750,
        "difficulty_factor": 1.05,
        "content_similarity": 0.342,
        "predicted_score": 64.84,
        "duration_minutes": 30,
        "recommendation_score": 232.36
    }

    sample_readiness = {
        "topic": "Algorithms",
        "readiness_score": 0.6085,
        "ready": True
    }

    sample_feedback = {
        "topic": "Functions",
        "previous_mastery": 0.505,
        "updated_mastery": 0.6085
    }

    result = engine.generate_explanation(
        content=sample_content,
        readiness=sample_readiness,
        priority_reason=(
            "Algorithms has an unresolved knowledge gap "
            "and its direct prerequisites are satisfied."
        ),
        feedback=sample_feedback
    )

    engine.print_explanation(result)
