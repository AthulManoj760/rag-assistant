
from rag.ingestion import extract_text_from_pdf, create_chunks
from rag.embeddings import EmbeddingModel
from rag.retrieval import retrieve_top_k


# Step 1: Read PDF
pages = extract_text_from_pdf("documents/Sample.pdf")

# Step 2: Create chunks
chunks = create_chunks(pages, chunk_size=300, overlap=50)

# Step 3: Generate chunk embeddings
embedding_model = EmbeddingModel()

chunk_texts = [chunk["content"] for chunk in chunks]

chunk_embeddings = embedding_model.generate_embeddings(chunk_texts)

# Step 4: Get user question
query = input("\nEnter your question: ")

# Step 5: Generate query embedding
query_embedding = embedding_model.generate_embedding(query)

# Step 6: Retrieve relevant chunks
results = retrieve_top_k(
    query_embedding,
    chunks,
    chunk_embeddings,
    top_k=3
)

# Step 7: Display results
print("\nMost relevant passages:\n")

for rank, result in enumerate(results, start=1):
    chunk = result["chunk"]

    print("\nRank:", rank)
    print("Chunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page"])
    print("Similarity:", round(result["similarity"], 4))
    print("Content:", chunk["content"])
    print("-" * 50)
