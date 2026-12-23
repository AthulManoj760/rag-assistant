
import numpy as np


def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)

    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    similarity = dot_product / (magnitude_a * magnitude_b)

    return float(similarity)


def retrieve_top_k(query_embedding, chunks, chunk_embeddings, top_k=3):

    if len(chunks) != len(chunk_embeddings):
        raise ValueError("Chunks and embeddings must have equal lengths")

    results = []

    for chunk, embedding in zip(chunks, chunk_embeddings):

        score = cosine_similarity(query_embedding, embedding)

        results.append({
            "chunk": chunk,
            "similarity": score
        })

    results.sort(
        key=lambda result: result["similarity"],
        reverse=True
    )

    return results[:top_k]
