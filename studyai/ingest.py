import os
import chromadb
import fitz  # reads PDFs
from sentence_transformers import SentenceTransformer

# bge-small only reads about 512 tokens. A long slide becomes one blurry
# vector, so pages longer than this are stored as overlapping pieces.
CHUNK_CHARS = 900
OVERLAP = 150
MIN_CHARS = 40


def read_pdf(path):
    pieces = []
    doc = fitz.open(path)
    for number, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        if text:
            pieces.append((number, text))
    return pieces


def split_page(text):
    """Keep short slides whole. Break long ones at a line or word boundary."""
    if len(text) <= CHUNK_CHARS:
        return [text]
    parts = []
    start = 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):
            window = text[start:end]
            cut = window.rfind("\n")
            if cut < CHUNK_CHARS // 2:
                cut = window.rfind(" ")
            if cut > 0:
                end = start + cut
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start = max(end - OVERLAP, start + 1)
    return parts


def read_all(folder="materials"):
    chunks = []
    seen = set()
    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith(".pdf"):
            continue
        path = os.path.join(folder, filename)
        for number, text in read_pdf(path):
            for piece in split_page(text):
                key = " ".join(piece.split())
                # Title-only slides and the same agenda repeated across weeks
                # crowd out the page that actually answers the question.
                if len(key) < MIN_CHARS or key in seen:
                    continue
                seen.add(key)
                chunks.append({"file": filename, "page": number, "text": piece})
    return chunks


def build_database():
    chunks = read_all()
    if not chunks:
        print("No text found. Check that your PDFs are in the 'materials' folder.")
        return

    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
    client = chromadb.PersistentClient(path="db")
    try:
        client.delete_collection("course")
    except Exception:
        pass
    collection = client.create_collection(
        "course",
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c["text"] for c in chunks]
    ids = [f'{c["file"]}-{c["page"]}-{i}' for i, c in enumerate(chunks)]
    metadata = [{"file": c["file"], "page": c["page"]} for c in chunks]
    vectors = embedder.encode(texts, normalize_embeddings=True).tolist()

    collection.upsert(ids=ids, documents=texts, metadatas=metadata, embeddings=vectors)
    print("Saved", len(chunks), "pieces to the filing cabinet!")


if __name__ == "__main__":
    build_database()
