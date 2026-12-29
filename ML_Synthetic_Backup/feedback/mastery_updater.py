# =========================================================
# LEARNOVA - AUTOMATIC MASTERY UPDATER
# =========================================================

import pandas as pd

from pathlib import Path
from datetime import date

from adaptive_feedback import AdaptiveFeedbackEngine


# =========================================================
# FILE PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MASTERY_PATH = PROJECT_ROOT / "data" / "topic_mastery.csv"

DEMO_PATH = PROJECT_ROOT / "data" / "topic_mastery_demo.csv"


# =========================================================
# MASTERY UPDATER
# =========================================================

class MasteryUpdater:

    def __init__(self, mastery_path=MASTERY_PATH):

        self.mastery_path = Path(mastery_path)

        self.feedback_engine = AdaptiveFeedbackEngine()

    # =====================================================
    # LOAD MASTERY DATA
    # =====================================================

    def load_mastery(self):

        mastery = pd.read_csv(self.mastery_path)

        return mastery

    # =====================================================
    # UPDATE STUDENT MASTERY
    # =====================================================

    def update_student_mastery(
        self,
        student_id,
        topic,
        score,
        max_score
    ):

        mastery = self.load_mastery()

        # Find the selected student and topic

        condition = (
            (mastery["student_id"] == student_id)
            &
            (mastery["topic_id"] == topic)
        )

        if condition.sum() != 1:

            raise ValueError(
                "Expected exactly one student-topic record."
            )

        # Get current mastery

        current_mastery = float(
            mastery.loc[
                condition,
                "mastery_level"
            ].iloc[0]
        )

        # Generate adaptive feedback

        feedback = self.feedback_engine.generate_feedback(
            student_id=student_id,
            topic=topic,
            current_mastery=current_mastery,
            score=score,
            max_score=max_score
        )

        # Update mastery level

        mastery.loc[
            condition,
            "mastery_level"
        ] = feedback["updated_mastery"]

        # Update date

        mastery.loc[
            condition,
            "last_updated"
        ] = date.today().isoformat()

        # Save safely using a temporary file

        temporary_path = self.mastery_path.with_suffix(
            ".tmp"
        )

        mastery.to_csv(
            temporary_path,
            index=False
        )

        temporary_path.replace(self.mastery_path)

        return feedback


# =========================================================
# TEST AUTOMATIC MASTERY UPDATE
# =========================================================

if __name__ == "__main__":

    # Create a fresh demo dataset.
    # Original mastery dataset remains unchanged.

    original_mastery = pd.read_csv(MASTERY_PATH)

    original_mastery.to_csv(
        DEMO_PATH,
        index=False
    )

    updater = MasteryUpdater(
        mastery_path=DEMO_PATH
    )

    feedback = updater.update_student_mastery(
        student_id="S001",
        topic="Functions",
        score=85,
        max_score=100
    )

    print("\n======================================")
    print("AUTOMATIC MASTERY UPDATE")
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

    print(f"Last Updated: {date.today().isoformat()}")

    print("\nMastery data updated successfully!")

    print("Updated file: data/topic_mastery_demo.csv")

    print("Original mastery dataset remains unchanged.")