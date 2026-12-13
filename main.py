
from rag.ingestion import extract_text_from_pdf, create_chunks
from rag.embeddings import EmbeddingModel

# Step 1: Extract PDF text
pages = extract_text_from_pdf("documents/Sample.pdf")

# Step 2: Create chunks
chunks = create_chunks(pages, chunk_size=300, overlap=50)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

# Step 3: Extract text from every chunk
chunk_texts = [chunk["content"] for chunk in chunks]

# Step 4: Generate embeddings
embedding_model = EmbeddingModel()

embeddings = embedding_model.generate_embeddings(chunk_texts)

# Step 5: Display results
print("\nEmbedding results:")
print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))
print("Dimensions per embedding:", len(embeddings[0]))
