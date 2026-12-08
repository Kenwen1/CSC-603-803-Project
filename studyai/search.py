import chromadb
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
collection = chromadb.PersistentClient(path="db").get_collection("course")

# bge-small was trained with this sentence in front of the question only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Cosine distance: 0 is a copy, 1 is unrelated. Drop weak hits, and drop hits
# that are much worse than the best one, so a title slide does not drag in
# five unrelated pages.
MAX_DISTANCE = 0.48
MAX_GAP = 0.10


def find_pieces(question, how_many=4):
    question = question.strip()
    if not question:
        return []
    available = collection.count()
    if available == 0:
        return []

    vector = embedder.encode(
        [QUERY_PREFIX + question],
        normalize_embeddings=True,
    ).tolist()
    pool = min(max(how_many * 4, how_many), available)
    results = collection.query(
        query_embeddings=vector,
        n_results=pool,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0]
    if not documents:
        return []
    best = results["distances"][0][0]
    pieces = []
    seen = set()
    for text, meta, distance in zip(
        documents, results["metadatas"][0], results["distances"][0]
    ):
        if distance > MAX_DISTANCE or distance > best + MAX_GAP:
            continue
        key = (meta["file"], meta["page"], " ".join(text.split()))
        if key in seen:
            continue
        seen.add(key)
        pieces.append(
            {
                "text": text,
                "file": meta["file"],
                "page": meta["page"],
                "distance": distance,
            }
        )
        if len(pieces) >= how_many:
            break
    return pieces


if __name__ == "__main__":
    for p in find_pieces("What is a transformer?"):
        print(f'{p["distance"]:.3f}', p["file"], "slide", p["page"])
        print(p["text"][:200])
        print("---")
