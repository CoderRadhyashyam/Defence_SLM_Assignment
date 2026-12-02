
from sentence_transformers import SentenceTransformer
import chromadb

DB_PATH = "data/chroma_db"

print("======================================")
print(" DEFENCE SLM - SEMANTIC SEARCH")
print("======================================")

# Load embedding model
print("\nLoading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded!")

# Connect to ChromaDB
client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_collection(
    name="defence_documents"
)

print("ChromaDB connected!")
print("Total vectors:", collection.count())


def search_documents(query, top_k=5):

    # Convert question into vector
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    # Search database
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count())
    )

    print("\nSEARCH RESULTS")
    print("=" * 60)

    if not results["documents"] or not results["documents"][0]:
        print("No relevant documents found.")
        return

    for i in range(len(results["documents"][0])):

        document = results["documents"][0][i]
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        similarity = 1 - distance

        print(f"\nResult {i + 1}")
        print("Source:", metadata["document"])
        print("Page:", metadata["page"])
        print("Similarity:", round(similarity, 4))

        print("\nContent:")
        print(document)

        print("-" * 60)


def main():

    while True:

        query = input(
            "\nAsk a Defence-related question (type exit to quit): "
        )

        if query.lower().strip() == "exit":
            print("Search system closed.")
            break

        if not query.strip():
            print("Please enter a question.")
            continue

        search_documents(query)


if __name__ == "__main__":
    main()
