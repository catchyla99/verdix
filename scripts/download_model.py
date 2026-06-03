"""
One-time script to download and cache the BGE embedding model.
Run this before ingestion so the model is cached locally.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

print("Downloading BAAI/bge-base-en-v1.5 model...", flush=True)
print("This downloads ~120MB the first time. Please wait.", flush=True)

try:
    from fastembed import TextEmbedding
    model = TextEmbedding(model_name="BAAI/bge-base-en-v1.5")
    result = list(model.embed(["test Indian legal query"]))
    print(f"Model downloaded and working! Vector dim: {len(result[0])}", flush=True)
    print("You can now run the ingestion script.", flush=True)
except Exception as e:
    print(f"FAILED: {e}", flush=True)
    sys.exit(1)
