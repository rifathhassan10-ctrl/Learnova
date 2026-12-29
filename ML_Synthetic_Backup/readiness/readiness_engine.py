import os
import sys
import pandas as pd


# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------
# IMPORT LEARNING MODULES
# ---------------------------------------------------------

from mastery.learning_mirror import LearningMirror
from mastery.knowledge_gap import KnowledgeGapEngine


# ---------------------------------------------------------
# DEVELOPMENT PREREQUISITE GRAPH
# ---------------------------------------------------------
# This is a synthetic development mapping.
# Replace it later if AMYPO provides official prerequisites.

PREREQUISITES = {
    "Python Basics": [],

    "Loops": [
        "Python Basics"
    ],

    "Functions": [
        "Python Basics",
        "Loops"
    ],

    "Arrays": [
        "Python Basics",
        "Loops"
    ],

    "Strings": [
        "Python Basics",
        "Loops"
    ],

    "OOP": [
        "Python Basics",
        "Functions"
    ],

    "Data Structures": [
        "Arrays",
        "Functions"
    ],

    "Algorithms": [
        "Data Structures",
        "Functions"
    ],

    "SQL": [],

    "Data Science": [
        "Python Basics",
        "Functions",
        "Arrays"
    ]
}


# ---------------------------------------------------------
# READINESS THRESHOLD
# ---------------------------------------------------------

READINESS_THRESHOLD = 0.60


# ---------------------------------------------------------
# READINESS ENGINE
# ---------------------------------------------------------

class ReadinessEngine:

    def __init__(self, mastery=None):
        """
        Initialize Learning Mirror and Knowledge Gap Engine.
        """

        self.mastery = mastery.copy() if mastery is not None else None
        if self.mastery is None:
            self.learning_mirror = LearningMirror()
            self.knowledge_gap_engine = KnowledgeGapEngine()
        else:
            required = {"student_id", "topic_id", "mastery_level"}
            if not required.issubset(self.mastery.columns):
                raise ValueError("Missing mastery columns")
            if self.mastery.duplicated(["student_id", "topic_id"]).any():
                raise ValueError("Duplicate student-topic mastery records")
            self.mastery["mastery_level"] = pd.to_numeric(
                self.mastery["mastery_level"], errors="raise"
            )
            if not self.mastery["mastery_level"].between(0, 1).all():
                raise ValueError("Mastery levels must be between 0 and 1")


    # -----------------------------------------------------
    # GET PREREQUISITES
    # -----------------------------------------------------

    def get_prerequisites(self, topic):
        """
        Returns the prerequisite topics required for a topic.
        """

        return PREREQUISITES.get(topic, [])


    # -----------------------------------------------------
    # CALCULATE READINESS
    # -----------------------------------------------------

    def calculate_readiness(self, topic, mastery_data):
        """
        Calculates how ready a student is for a topic.

        The weakest prerequisite determines readiness.
        """

        prerequisites = self.get_prerequisites(topic)

        # No prerequisites means fully ready.
        if not prerequisites:
            return {
                "topic": topic,
                "readiness_score": 1.0,
                "ready": True,
                "prerequisites": []
            }

        prerequisite_scores = []

        for prerequisite in prerequisites:

            mastery = mastery_data.get(
                prerequisite,
                0.0
            )

            prerequisite_scores.append({
                "topic": prerequisite,
                "mastery": mastery
            })

        # Weakest prerequisite determines readiness.
        readiness_score = min(
            item["mastery"]
            for item in prerequisite_scores
        )

        ready = (
            readiness_score >= READINESS_THRESHOLD
        )

        return {
            "topic": topic,
            "readiness_score": readiness_score,
            "ready": ready,
            "prerequisites": prerequisite_scores
        }


    # -----------------------------------------------------
    # FIND BLOCKING PREREQUISITES
    # -----------------------------------------------------

    def find_blocking_prerequisites(
        self,
        topic,
        mastery_data
    ):
        """
        Returns prerequisites whose mastery is below
        the readiness threshold.
        """

        prerequisites = self.get_prerequisites(topic)

        blocking = []

        for prerequisite in prerequisites:

            mastery = mastery_data.get(
                prerequisite,
                0.0
            )

            if mastery < READINESS_THRESHOLD:

                blocking.append({
                    "topic": prerequisite,
                    "mastery": mastery,
                    "required": READINESS_THRESHOLD
                })

        return blocking


    # -----------------------------------------------------
    # CHECK A CONTENT ITEM
    # -----------------------------------------------------

    def check_content_readiness(
        self,
        content_row,
        mastery_data
    ):
        """
        Checks whether a specific content item is suitable
        for the student.
        """

        topic = content_row["topic"]

        readiness = self.calculate_readiness(
            topic,
            mastery_data
        )

        blocking = self.find_blocking_prerequisites(
            topic,
            mastery_data
        )

        return {
            "content_id": content_row["content_id"],
            "title": content_row["title"],
            "topic": topic,
            "readiness_score": readiness["readiness_score"],
            "ready": readiness["ready"],
            "blocking_prerequisites": blocking
        }


    # -----------------------------------------------------
    # FILTER READY CONTENT
    # -----------------------------------------------------

    def filter_ready_content(
        self,
        content,
        mastery_data
    ):
        """
        Keeps only content for which the student is ready.
        """

        ready_content = []

        for _, row in content.iterrows():

            result = self.check_content_readiness(
                row,
                mastery_data
            )

            if result["ready"]:
                ready_content.append(row)

        if not ready_content:
            return pd.DataFrame(
                columns=content.columns
            )

        return pd.DataFrame(ready_content)


    # -----------------------------------------------------
    # FIND WHAT SHOULD BE LEARNED FIRST
    # -----------------------------------------------------

    def find_next_prerequisite(
        self,
        topic,
        mastery_data
    ):
        """
        If a student is not ready for a topic,
        returns the weakest blocking prerequisite.
        """

        blocking = self.find_blocking_prerequisites(
            topic,
            mastery_data
        )

        if not blocking:
            return None

        weakest = min(
            blocking,
            key=lambda x: x["mastery"]
        )

        return weakest["topic"]


    # -----------------------------------------------------
    # GET STUDENT MASTERY
    # -----------------------------------------------------

    def get_student_mastery(self, student_id):
        """
        Gets the student's current mastery directly
        from the Learning Mirror.
        """

        if self.mastery is not None:
            rows = self.mastery[self.mastery["student_id"] == student_id]
            return dict(zip(rows["topic_id"], rows["mastery_level"].astype(float)))

        return self.learning_mirror.get_all_mastery(
            student_id
        )


    # -----------------------------------------------------
    # GET KNOWLEDGE GAPS
    # -----------------------------------------------------

    def get_knowledge_gaps(self, student_id):
        """
        Gets the student's knowledge gaps from
        the Knowledge Gap Engine.
        """

        if self.mastery is not None:
            return [
                {"topic": topic, "mastery": value}
                for topic, value in self.get_student_mastery(student_id).items()
                if value < READINESS_THRESHOLD
            ]

        return self.knowledge_gap_engine.find_knowledge_gaps(
            student_id
        )


    # -----------------------------------------------------
    # FIND PRIORITY TOPICS
    # -----------------------------------------------------

    def get_priority_topics(self, student_id):
        """
        Combines:

        Learning Mirror
              ↓
        Knowledge Gap
              ↓
        Readiness
              ↓
        Priority Topic

        A topic that is blocked by a weak prerequisite
        causes that prerequisite to become a priority.
        """

        mastery_data = self.get_student_mastery(
            student_id
        )

        knowledge_gaps = self.get_knowledge_gaps(
            student_id
        )

        priority_topics = {}

        for gap in knowledge_gaps:

            topic = gap["topic"]
            topic_mastery = gap["mastery"]

            readiness = self.calculate_readiness(
                topic,
                mastery_data
            )

            # -------------------------------------------------
            # CASE 1:
            # Topic is blocked by a weak prerequisite.
            # -------------------------------------------------

            if not readiness["ready"]:

                blocking = self.find_blocking_prerequisites(
                    topic,
                    mastery_data
                )

                for item in blocking:

                    prerequisite = item["topic"]
                    prerequisite_mastery = item["mastery"]

                    if prerequisite not in priority_topics:

                        priority_topics[prerequisite] = {
                            "topic": prerequisite,
                            "mastery": prerequisite_mastery,
                            "priority": "HIGH",
                            "reason": (
                                f"Prerequisite for {topic}"
                            ),
                            "blocks": [topic]
                        }

                    else:

                        priority_topics[
                            prerequisite
                        ]["blocks"].append(topic)

            # -------------------------------------------------
            # CASE 2:
            # Topic itself is ready but is a knowledge gap.
            # -------------------------------------------------

            else:

                if topic not in priority_topics:

                    priority_topics[topic] = {
                        "topic": topic,
                        "mastery": topic_mastery,
                        "priority": "HIGH",
                        "reason": "Knowledge gap",
                        "blocks": []
                    }

        # Convert dictionary to list.
        priority_list = list(
            priority_topics.values()
        )

        # Sort weakest topic first.
        priority_list.sort(
            key=lambda item: item["mastery"]
        )

        return priority_list


    # -----------------------------------------------------
    # PRINT PRIORITY TOPICS
    # -----------------------------------------------------

    def print_priority_topics(self, student_id):
        """
        Displays the final readiness-based priorities.
        """

        priority_topics = self.get_priority_topics(
            student_id
        )

        print()
        print("=" * 60)
        print("READINESS-BASED PRIORITY TOPICS")
        print("=" * 60)

        print(f"Student: {student_id}")
        print()

        if not priority_topics:

            print("No priority topics found.")
            return

        for index, item in enumerate(
            priority_topics,
            start=1
        ):

            print(
                f"{index}. {item['topic']}"
                f" → mastery {item['mastery']:.3f}"
                f" → {item['priority']}"
            )

            print(
                f"   Reason: {item['reason']}"
            )

            if item["blocks"]:

                print(
                    "   Blocks: "
                    + ", ".join(item["blocks"])
                )


    # -----------------------------------------------------
    # PRINT READINESS INFORMATION
    # -----------------------------------------------------

    def print_readiness(
        self,
        topic,
        mastery_data
    ):
        """
        Prints readiness information for a topic.
        """

        result = self.calculate_readiness(
            topic,
            mastery_data
        )

        print()
        print("=" * 60)
        print("READINESS ANALYSIS")
        print("=" * 60)

        print("Topic:", topic)

        print(
            "Readiness Score:",
            round(
                result["readiness_score"],
                3
            )
        )

        if result["ready"]:

            print("Status: READY")

        else:

            print("Status: NOT READY")

            print()
            print("Missing Prerequisites:")

            for item in result["prerequisites"]:

                if item["mastery"] < READINESS_THRESHOLD:

                    print(
                        f"  {item['topic']} "
                        f"→ mastery "
                        f"{item['mastery']:.2f}"
                    )


# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------

def main():

    engine = ReadinessEngine()

    student_id = "S001"

    # ---------------------------------------------
    # Test existing readiness functionality
    # ---------------------------------------------

    mastery = engine.get_student_mastery(
        student_id
    )

    engine.print_readiness(
        "Algorithms",
        mastery
    )

    # ---------------------------------------------
    # Test Knowledge Gap + Readiness integration
    # ---------------------------------------------

    print()
    print("=" * 60)
    print("KNOWLEDGE GAP + READINESS INTEGRATION")
    print("=" * 60)

    gaps = engine.get_knowledge_gaps(
        student_id
    )

    print()
    print("Knowledge Gaps:")

    for gap in gaps:

        print(
            f"{gap['topic']:<20}"
            f" → mastery {gap['mastery']:.3f}"
        )

    # ---------------------------------------------
    # Final priority topics
    # ---------------------------------------------

    engine.print_priority_topics(
        student_id
    )


# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------

if __name__ == "__main__":
    main()