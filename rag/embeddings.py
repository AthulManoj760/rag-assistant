from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def generate_embedding(self, text):
        return self.model.encode(text)

    def generate_embeddings(self, texts):
        return self.model.encode(texts)


if __name__ == "__main__":

    embedding_model = EmbeddingModel()

    sentences = [
        "Python is a programming language.",
        "Python is used for software development.",
        "The weather is very pleasant today."
    ]

    vectors = embedding_model.generate_embeddings(sentences)

    print("Number of sentences:", len(sentences))
    print("Number of vectors:", len(vectors))
    print("Dimensions per vector:", len(vectors[0]))
