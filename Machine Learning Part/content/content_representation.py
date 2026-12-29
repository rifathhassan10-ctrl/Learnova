import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# CONTENT REPRESENTATION ENGINE
# =========================================================

class ContentRepresentation:

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english"
        )

        self.content_vectors = None
        self.content_data = None


    # =====================================================
    # BUILD CONTENT TEXT
    # =====================================================

    def build_content_text(self, content):

        content = content.copy()

        content["content_text"] = (
            content["title"].fillna("")
            + " "
            + content["topic"].fillna("")
            + " "
            + content["subtopic"].fillna("")
            + " "
            + content["format"].fillna("")
        )

        return content


    # =====================================================
    # FIT CONTENT REPRESENTATION
    # =====================================================

    def fit(self, content):

        content = self.build_content_text(
            content
        )

        self.content_data = content.reset_index(
            drop=True
        )

        self.content_vectors = (
            self.vectorizer.fit_transform(
                self.content_data["content_text"]
            )
        )

        return self


    # =====================================================
    # FIND SIMILAR CONTENT
    # =====================================================

    def find_similar_content(
        self,
        content_id,
        top_k=5
    ):

        if self.content_vectors is None:

            raise ValueError(
                "Content representation has not been fitted."
            )

        matches = self.content_data[
            self.content_data["content_id"]
            == content_id
        ]

        if matches.empty:

            return pd.DataFrame()

        index = matches.index[0]

        similarity_scores = cosine_similarity(
            self.content_vectors[index],
            self.content_vectors
        )[0]

        results = self.content_data.copy()

        results["similarity_score"] = (
            similarity_scores
        )

        # Don't recommend the same content
        results = results[
            results["content_id"] != content_id
        ]

        results = results.sort_values(
            by="similarity_score",
            ascending=False
        )

        return results.head(top_k)


    # =====================================================
    # FIND CONTENT FOR A TOPIC
    # =====================================================

    def find_topic_content(
        self,
        topic,
        top_k=5
    ):

        if self.content_data is None:

            raise ValueError(
                "Content representation has not been fitted."
            )

        topic_content = self.content_data[
            self.content_data["topic"]
            .str.lower()
            == topic.lower()
        ].copy()

        if topic_content.empty:

            return pd.DataFrame()

        # Create a topic query vector

        query_vector = (
            self.vectorizer.transform(
                [topic]
            )
        )

        similarity_scores = cosine_similarity(
            query_vector,
            self.content_vectors
        )[0]

        topic_content["similarity_score"] = (
            similarity_scores[
                topic_content.index
            ]
        )

        topic_content = topic_content.sort_values(
            by="similarity_score",
            ascending=False
        )

        return topic_content.head(
            top_k
        )


    # =====================================================
    # ADD SIMILARITY SCORES TO CANDIDATES
    # =====================================================

    def add_similarity_scores(
        self,
        candidates,
        topic
    ):

        candidates = candidates.copy()

        if candidates.empty:

            return candidates

        query_vector = (
            self.vectorizer.transform(
                [topic]
            )
        )

        similarity_scores = cosine_similarity(
            query_vector,
            self.content_vectors
        )[0]

        score_map = dict(
            zip(
                self.content_data["content_id"],
                similarity_scores
            )
        )

        candidates["content_similarity"] = (
            candidates["content_id"]
            .map(score_map)
            .fillna(0)
        )

        return candidates


# =========================================================
# DEMO
# =========================================================

def main():

    content = pd.read_csv(
        "data/content_catalog.csv"
    )

    engine = ContentRepresentation()

    engine.fit(
        content
    )

    print(
        "\n======================================"
    )

    print(
        "CONTENT REPRESENTATION TEST"
    )

    print(
        "======================================"
    )

    topic = "Arrays"

    results = engine.find_topic_content(
        topic,
        top_k=5
    )

    print(
        f"\nContent related to: {topic}"
    )

    for _, row in results.iterrows():

        print(
            f"\nContent ID: "
            f"{row['content_id']}"
        )

        print(
            f"Title: {row['title']}"
        )

        print(
            f"Topic: {row['topic']}"
        )

        print(
            f"Subtopic: {row['subtopic']}"
        )

        print(
            f"Similarity: "
            f"{row['similarity_score']:.3f}"
        )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    main()