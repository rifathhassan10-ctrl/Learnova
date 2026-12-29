# =========================================================
# LEARNOVA - ADAPTIVE FEEDBACK ENGINE
# =========================================================

class AdaptiveFeedbackEngine:

    def __init__(
        self,
        old_weight=0.70,
        mastery_threshold=0.60
    ):
        self.old_weight = old_weight
        self.new_weight = 1 - old_weight
        self.mastery_threshold = mastery_threshold

    # =====================================================
    # CALCULATE UPDATED MASTERY
    # =====================================================

    def update_mastery(
        self,
        current_mastery,
        score,
        max_score
    ):

        if max_score <= 0:
            raise ValueError(
                "Maximum score must be greater than zero."
            )

        if not 0 <= score <= max_score:
            raise ValueError("Invalid assessment score.")

        if not 0 <= current_mastery <= 1:
            raise ValueError("Invalid mastery level.")

        assessment_performance = score / max_score

        updated_mastery = (
            self.old_weight * current_mastery
            +
            self.new_weight * assessment_performance
        )

        return round(updated_mastery, 4)

    # =====================================================
    # ANALYZE LEARNING PROGRESS
    # =====================================================

    def analyze_progress(
        self,
        current_mastery,
        updated_mastery
    ):

        mastery_change = round(
            updated_mastery - current_mastery,
            4
        )

        if mastery_change > 0:
            progress = "Improved"

        elif mastery_change < 0:
            progress = "Declined"

        else:
            progress = "No Change"

        return mastery_change, progress

    # =====================================================
    # DETERMINE NEXT LEARNING ACTION
    # =====================================================

    def determine_next_action(
        self,
        updated_mastery
    ):

        if updated_mastery < 0.40:
            return "Relearn foundational concepts"

        elif updated_mastery < self.mastery_threshold:
            return "Continue learning and practice"

        else:
            return "Re-evaluate readiness for next topic"

    # =====================================================
    # GENERATE ADAPTIVE FEEDBACK
    # =====================================================

    def generate_feedback(
        self,
        student_id,
        topic,
        current_mastery,
        score,
        max_score
    ):

        updated_mastery = self.update_mastery(
            current_mastery,
            score,
            max_score
        )

        mastery_change, progress = (
            self.analyze_progress(
                current_mastery,
                updated_mastery
            )
        )

        next_action = self.determine_next_action(
            updated_mastery
        )

        return {
            "student_id": student_id,
            "topic": topic,
            "previous_mastery": current_mastery,
            "assessment_score": round(
                (score / max_score) * 100, 2
            ),
            "updated_mastery": updated_mastery,
            "mastery_change": mastery_change,
            "progress": progress,
            "knowledge_gap": (
                updated_mastery < self.mastery_threshold
            ),
            "next_action": next_action
        }


# =========================================================
# TEST ADAPTIVE FEEDBACK ENGINE
# =========================================================

if __name__ == "__main__":

    engine = AdaptiveFeedbackEngine()

    feedback = engine.generate_feedback(
        student_id="S001",
        topic="Functions",
        current_mastery=0.505,
        score=85,
        max_score=100
    )

    print("\n======================================")
    print("ADAPTIVE FEEDBACK ENGINE")
    print("======================================")

    print(f"Student ID: {feedback['student_id']}")
    print(f"Topic: {feedback['topic']}")

    print(
        f"Previous Mastery: "
        f"{feedback['previous_mastery']:.4f}"
    )

    print(
        f"Assessment Score: "
        f"{feedback['assessment_score']:.2f}%"
    )

    print(
        f"Updated Mastery: "
        f"{feedback['updated_mastery']:.4f}"
    )

    print(
        f"Mastery Change: "
        f"{feedback['mastery_change']:+.4f}"
    )

    print(f"Progress: {feedback['progress']}")

    print(
        f"Knowledge Gap: "
        f"{feedback['knowledge_gap']}"
    )

    print(
        f"Next Action: "
        f"{feedback['next_action']}"
    )