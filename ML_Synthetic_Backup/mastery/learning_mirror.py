import os
import sys


# Project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Allow importing mastery_engine.py when running this file directly
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from mastery.mastery_engine import MasteryEngine


class LearningMirror:
    """
    Represents the current learning state of a student.

    The Learning Mirror answers:

        "What does this student currently know?"
    """

    def __init__(self):
        self.mastery_engine = MasteryEngine()

    def get_learning_state(self, student_id):
        """
        Return the complete learning state of a student.
        """

        mastery = self.mastery_engine.get_student_mastery(
            student_id
        )

        learning_state = {
            "student_id": student_id,
            "mastery": mastery
        }

        return learning_state

    def get_mastery(self, student_id, topic_id):
        """
        Return mastery for a specific topic.
        """

        return self.mastery_engine.get_topic_mastery(
            student_id,
            topic_id
        )

    def get_all_mastery(self, student_id):
        """
        Return all topic mastery values for a student.
        """

        return self.mastery_engine.get_student_mastery(
            student_id
        )

    def print_learning_mirror(self, student_id):
        """
        Display the student's current learning state.
        """

        learning_state = self.get_learning_state(
            student_id
        )

        print()
        print("=" * 50)
        print("LEARNING MIRROR")
        print("=" * 50)

        print(f"Student: {learning_state['student_id']}")

        print()
        print("Current Learning State")
        print("-" * 50)

        mastery = learning_state["mastery"]

        if not mastery:
            print("No learning data found.")
            return

        for topic, value in mastery.items():

            percentage = value * 100

            print(
                f"{topic:<20} → "
                f"{value:.3f} "
                f"({percentage:.1f}%)"
            )


def main():
    """
    Test the Learning Mirror.
    """

    mirror = LearningMirror()

    student_id = "S001"

    mirror.print_learning_mirror(student_id)

    print()
    print("Specific Topic Check")

    loops = mirror.get_mastery(
        student_id,
        "Loops"
    )

    print(f"Loops mastery → {loops:.3f}")


if __name__ == "__main__":
    main()