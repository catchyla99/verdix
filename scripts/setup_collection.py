"""
Run once to create the Qdrant collection.
Usage: python scripts/setup_collection.py [--reset]
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qdrant_client import QdrantClient
from data.upload.qdrant_uploader import create_collection
import config

if __name__ == "__main__":
    client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
    force = "--reset" in sys.argv
    create_collection(client, force_recreate=force)
    print("Collection ready.")
