import os
import sys


# Project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Allow imports when this file is run directly
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from mastery.learning_mirror import LearningMirror


class KnowledgeGapEngine:
    """
    Identifies topics where a student has insufficient mastery.

    The Knowledge Gap Engine uses the Learning Mirror as its
    source of the student's current learning state.
    """

    # Development thresholds
    WEAK_THRESHOLD = 0.60
    MODERATE_THRESHOLD = 0.75

    def __init__(self):
        self.learning_mirror = LearningMirror()

    def classify_mastery(self, mastery):
        """
        Classify a mastery value as Weak, Moderate, or Strong.
        """

        if mastery < self.WEAK_THRESHOLD:
            return "Weak"

        elif mastery < self.MODERATE_THRESHOLD:
            return "Moderate"

        else:
            return "Strong"

    def is_knowledge_gap(self, mastery):
        """
        Determine whether a topic should be considered
        a knowledge gap.

        For the current development system, topics below
        60% mastery are considered knowledge gaps.
        """

        return mastery < self.WEAK_THRESHOLD

    def find_knowledge_gaps(self, student_id):
        """
        Find all knowledge gaps for a student.
        """

        mastery_data = self.learning_mirror.get_all_mastery(
            student_id
        )

        gaps = []

        for topic, mastery in mastery_data.items():

            level = self.classify_mastery(mastery)

            if self.is_knowledge_gap(mastery):

                gaps.append({
                    "topic": topic,
                    "mastery": mastery,
                    "level": level,
                    "knowledge_gap": True
                })

        # Weakest topics first
        gaps.sort(
            key=lambda item: item["mastery"]
        )

        return gaps

    def analyze_student(self, student_id):
        """
        Analyze all topics for a student and return
        their complete mastery classification.
        """

        mastery_data = self.learning_mirror.get_all_mastery(
            student_id
        )

        analysis = []

        for topic, mastery in mastery_data.items():

            level = self.classify_mastery(mastery)

            analysis.append({
                "topic": topic,
                "mastery": mastery,
                "level": level,
                "knowledge_gap": self.is_knowledge_gap(
                    mastery
                )
            })

        # Weakest topics first
        analysis.sort(
            key=lambda item: item["mastery"]
        )

        return analysis

    def print_analysis(self, student_id):
        """
        Print the student's complete knowledge-gap analysis.
        """

        analysis = self.analyze_student(student_id)

        print()
        print("=" * 60)
        print("KNOWLEDGE GAP ANALYSIS")
        print("=" * 60)

        print(f"Student: {student_id}")

        print()
        print(
            f"{'Topic':<20}"
            f"{'Mastery':<12}"
            f"{'Level':<12}"
            f"Knowledge Gap"
        )

        print("-" * 60)

        for item in analysis:

            print(
                f"{item['topic']:<20}"
                f"{item['mastery']:<12.3f}"
                f"{item['level']:<12}"
                f"{item['knowledge_gap']}"
            )

    def print_gaps(self, student_id):
        """
        Print only the identified knowledge gaps.
        """

        gaps = self.find_knowledge_gaps(student_id)

        print()
        print("=" * 60)
        print("IDENTIFIED KNOWLEDGE GAPS")
        print("=" * 60)

        if not gaps:
            print("No knowledge gaps detected.")
            return

        for index, gap in enumerate(gaps, start=1):

            print(
                f"{index}. {gap['topic']}"
                f" → mastery {gap['mastery']:.3f}"
            )


def main():
    """
    Test the Knowledge Gap Engine.
    """

    engine = KnowledgeGapEngine()

    student_id = "S001"

    engine.print_analysis(student_id)

    engine.print_gaps(student_id)


if __name__ == "__main__":
    main()