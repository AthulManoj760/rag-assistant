
from rag.ingestion import extract_text_from_pdf, create_chunks

# Read the PDF
pages = extract_text_from_pdf("documents/Sample.pdf")

print("Total pages:", len(pages))

# Divide the extracted text into chunks
chunks = create_chunks(pages, chunk_size=300)

print("Total chunks:", len(chunks))

# Display the first chunk
if chunks:
    print("\nFirst chunk:")
    print(chunks[0])

test_pages = [{
    "page": 1,
    "content": " ".join(["word"] * 700)
}]

test_chunks = create_chunks(test_pages, 300, 50)

print("\nOverlap verification:")

for chunk in test_chunks:
    print(
        "Chunk:", chunk["chunk_id"],
        "| Words:", len(chunk["content"].split())
    )