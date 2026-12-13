
from pypdf import PdfReader


def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        pages.append({
            "page": page_number,
            "content": text
        })

    return pages



def create_chunks(pages, chunk_size=300, overlap=50):
    chunks = []
    chunk_id = 1

    # Validate chunk settings
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size")

    for page in pages:
        words = page["content"].split()

        start = 0

        while start < len(words):
            end = start + chunk_size

            chunk_words = words[start:end]

            if not chunk_words:
                break

            chunks.append({
                "chunk_id": chunk_id,
                "content": " ".join(chunk_words),
                "page": page["page"],
                "document": "Sample.pdf"
            })

            chunk_id += 1

            # Move forward, keeping the overlap
            start += chunk_size - overlap

    return chunks
