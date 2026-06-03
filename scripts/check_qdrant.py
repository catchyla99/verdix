import requests

URL = "https://2bafb069-9ce5-4b35-b909-7695ddd02ef9.eu-west-2-0.aws.cloud.qdrant.io:6333"
KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6MWEyZTIwNTgtMDc1MC00MDI0LTg4MzUtNjU1YzE4M2NiODA5In0.XnWuTPQVW5DMcOOwI0d-wD1A3lwA8G1ZlnhYg_XKxJM"
H = {"api-key": KEY, "Content-Type": "application/json"}

r = requests.post(f"{URL}/collections/verdix_legal/points/count", headers=H, json={})
print("Total points:", r.json()["result"]["count"])

for src in ["qa", "act", "pdf", "fir", "ipc", "judgement", "article"]:
    r = requests.post(f"{URL}/collections/verdix_legal/points/scroll", headers=H, json={
        "filter": {"must": [{"key": "source_type", "match": {"value": src}}]},
        "limit": 1, "with_payload": True, "with_vector": False
    })
    pts = r.json().get("result", {}).get("points", [])
    if pts:
        pl = pts[0]["payload"]
        name = pl.get("source_name", "?")[:60]
        text = pl.get("chunk_text", "")[:150]
        cat  = pl.get("category", "?")
        print(f"\n[{src}] {name}")
        print(f"  category: {cat}")
        print(f"  text: {text}...")
