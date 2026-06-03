import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "verdix_legal")
TOP_K = int(os.getenv("TOP_K", "8"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "google/gemma-4-26b-a4b-it:free")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "meta-llama/llama-3.1-8b-instruct:free")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
VECTOR_SIZE = 768  # BGE-base-en-v1.5 output dimensions
