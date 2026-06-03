"""
Quick sanity check after ingestion.
Usage: python scripts/verify_qdrant.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qdrant_client import QdrantClient
from rag.pipeline import get_sources
import config


def verify():
    client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)

    count = client.count(collection_name=config.COLLECTION_NAME).count
    print(f"\nTotal vectors in '{config.COLLECTION_NAME}': {count}\n")

    if count == 0:
        print("Collection is empty. Run scripts/run_ingestion.py first.")
        return

    test_queries = [
        "What is the punishment for murder?",
        "What are my rights if arrested?",
        "Explain Article 21 of the Constitution",
        "How to file an FIR?",
        "What is dowry death under BNS?",
    ]

    for q in test_queries:
        print(f"Query: {q}")
        results = get_sources(q, top_k=3)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r.get('source_name')} | Score: {r.get('score'):.3f} | {r.get('chunk_text', '')[:80]}...")
        print()


if __name__ == "__main__":
    verify()
