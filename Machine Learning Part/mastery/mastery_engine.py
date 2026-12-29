import os
import pandas as pd


# Project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# PS4 data folder
DATA_PATH = os.path.join(PROJECT_ROOT, "data")

# Topic mastery dataset
MASTERY_FILE = os.path.join(DATA_PATH, "topic_mastery.csv")


class MasteryEngine:
    """
    Handles topic-wise mastery information for students.

    The current PS4 development dataset already provides:
        student_id
        topic_id
        mastery_level
        last_updated
    """

    def __init__(self, mastery_file=MASTERY_FILE):
        self.mastery_file = mastery_file
        self.mastery_data = None

        self.load_mastery_data()

    def load_mastery_data(self):
        """Load and validate the topic mastery dataset."""

        if not os.path.exists(self.mastery_file):
            raise FileNotFoundError(
                f"Mastery file not found: {self.mastery_file}"
            )

        self.mastery_data = pd.read_csv(self.mastery_file)

        required_columns = [
            "student_id",
            "topic_id",
            "mastery_level",
            "last_updated"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in self.mastery_data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in topic_mastery.csv: {missing_columns}"
            )

        # Make sure mastery is numeric
        self.mastery_data["mastery_level"] = pd.to_numeric(
            self.mastery_data["mastery_level"],
            errors="coerce"
        )

        # Keep mastery within the expected 0–1 range
        self.mastery_data["mastery_level"] = (
            self.mastery_data["mastery_level"]
            .clip(0, 1)
        )

        print("Mastery data loaded successfully!")

    def get_student_mastery(self, student_id):
        """
        Return all topic mastery values for one student.
        """

        student_data = self.mastery_data[
            self.mastery_data["student_id"] == student_id
        ].copy()

        if student_data.empty:
            return {}

        mastery = {}

        for _, row in student_data.iterrows():
            mastery[row["topic_id"]] = float(row["mastery_level"])

        return mastery

    def get_topic_mastery(self, student_id, topic_id):
        """
        Return mastery for one student and one topic.
        """

        student_data = self.mastery_data[
            (self.mastery_data["student_id"] == student_id)
            & (self.mastery_data["topic_id"] == topic_id)
        ]

        if student_data.empty:
            return None

        return float(student_data.iloc[0]["mastery_level"])

    def get_all_students(self):
        """
        Return all unique student IDs.
        """

        return sorted(
            self.mastery_data["student_id"]
            .dropna()
            .unique()
            .tolist()
        )

    def get_all_mastery(self):
        """
        Return the complete mastery dataset.
        """

        return self.mastery_data.copy()

    def print_student_mastery(self, student_id):
        """
        Print a readable mastery report for one student.
        """

        mastery = self.get_student_mastery(student_id)

        print()
        print("=" * 40)
        print(f"MASTERY REPORT — {student_id}")
        print("=" * 40)

        if not mastery:
            print("No mastery data found.")
            return

        for topic, value in mastery.items():
            print(f"{topic:<20} → {value:.2f}")


def main():
    """Test the Mastery Engine."""

    engine = MasteryEngine()

    student_id = "S001"

    engine.print_student_mastery(student_id)

    print()
    print("Loops mastery:")

    loops_mastery = engine.get_topic_mastery(
        student_id,
        "Loops"
    )

    print(f"Loops → {loops_mastery:.3f}")


if __name__ == "__main__":
    main()