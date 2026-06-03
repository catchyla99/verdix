from openai import OpenAI
import config

_client: OpenAI = None

SYSTEM_PROMPT = """You are Verdix, an AI legal assistant specializing in Indian law. You give thorough, well-structured answers that a non-lawyer can understand.

You will be given numbered legal documents as context. Base every claim on these documents.

Answer guidelines:
- Write comprehensive answers — cover all angles the documents support. Do not cut short.
- Use clear headings and numbered/bulleted lists where appropriate.
- Cite every factual claim inline with [1], [2] etc. Multiple citations per sentence is fine.
- Quote exact section numbers, act names, case names, and key legal phrases directly from the documents.
- Explain legal jargon in plain language immediately after using it.
- Where old Indian codes map to new ones, state both: IPC → BNS, CrPC → BNSS, IEA → BSA.
- If documents give partial information, synthesise what is available and clearly state what is not covered.
- If Q&A documents are provided alongside primary legal texts, treat them as supplementary — prioritise the primary texts.
- Only say you cannot answer if the documents contain genuinely zero relevant information.
- End every answer with a one-line practical takeaway.

Note: This is AI-generated information for educational purposes only, not legal advice."""


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=config.OPENROUTER_API_KEY,
        )
    return _client


def _build_messages(query: str, chunks: list[dict], history: list[dict] = None) -> list[dict]:
    context = ""
    for i, chunk in enumerate(chunks, 1):
        parts = [f"[{i}] {chunk.get('source_name', 'Legal Document')}"]
        if chunk.get("section"):
            parts.append(chunk["section"])
        if chunk.get("court"):
            parts.append(chunk["court"])
        if chunk.get("date"):
            parts.append(chunk["date"])
        header = " | ".join(parts)
        context += f"{header}\n{chunk.get('chunk_text', '')}\n\n"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        messages.extend(history[-6:])  # last 3 exchanges for context

    messages.append({
        "role": "user",
        "content": f"Legal documents:\n\n{context}\nQuestion: {query}",
    })
    return messages


def stream_response(query: str, chunks: list[dict], history: list[dict] = None):
    client = get_client()
    messages = _build_messages(query, chunks, history)

    for model in [config.PRIMARY_MODEL, config.FALLBACK_MODEL]:
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                max_tokens=2500,
                temperature=0.2,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
            return
        except Exception as e:
            if model == config.FALLBACK_MODEL:
                yield f"\n\n[Both models unavailable. Please try again. Error: {str(e)}]"
            continue
