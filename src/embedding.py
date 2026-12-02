
from pathlib import Path
import json
import sys

print("Starting Defence SLM Embedding Pipeline...")

# Import libraries
try:
    from sentence_transformers import SentenceTransformer
    import chromadb
except ImportError as e:
    print("Missing library:", e)
    sys.exit(1)

# File paths
CHUNK_FILE = Path("data/chunks/all_chunks.json")
DB_PATH = "data/chroma_db"

# Check input file
if not CHUNK_FILE.exists():
    print("ERROR: Chunk file not found!")
    sys.exit(1)

# Load chunks
with open(CHUNK_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("Total chunks loaded:", len(chunks))

if not chunks:
    print("ERROR: No chunks available!")
    sys.exit(1)

# Load embedding model
print("\nLoading local embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")

# Initialize ChromaDB
print("\nInitializing ChromaDB...")

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name="defence_documents",
    metadata={"hnsw:space": "cosine"}
)

print("ChromaDB initialized!")

# Generate embeddings and store
BATCH_SIZE = 100

for start in range(0, len(chunks), BATCH_SIZE):

    batch = chunks[start:start + BATCH_SIZE]

    texts = [item["text"] for item in batch]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    ids = [
        f"{item['document']}_page{item['page']}_chunk{item['chunk_id']}"
        for item in batch
    ]

    metadatas = [
        {
            "document": item["document"],
            "page": item["page"],
            "chunk_id": item["chunk_id"]
        }
        for item in batch
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print(
        f"Processed {min(start + BATCH_SIZE, len(chunks))}"
        f"/{len(chunks)} chunks"
    )

print("\n================================")
print("EMBEDDING PIPELINE COMPLETED")
print("================================")

print("Total vectors:", collection.count())
print("Database:", DB_PATH)
