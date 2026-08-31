import json
import re
from getpass import getpass
from urllib.request import Request, urlopen

import chromadb
from google import genai


# Set this to the exact model name loaded in GPT4All Desktop.
GPT4ALL_MODEL = "Phi-3 Mini Instruct"
GPT4ALL_API = "http://127.0.0.1:4891/v1/chat/completions"

GEMINI_MODEL = "gemini-3.7-flash"
EMBEDDING_MODEL = "gemini-embedding-2"


def get_pasted_text():
    print("Paste your text below.")
    print("Type END on a new line when finished.\n")

    lines = []

    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)

    return "\n".join(lines).strip()


def split_text(text, chunk_size=1200, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start + 500:
                end = last_space

        chunks.append(text[start:end].strip())

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def call_gpt4all(prompt):
    """Use the GPT4All Desktop Local API Server."""
    data = json.dumps(
        {
            "model": GPT4ALL_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 100,
        }
    ).encode("utf-8")

    request = Request(
        GPT4ALL_API,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    with urlopen(request, timeout=120) as response:
        result = json.load(response)

    return result["choices"][0]["message"]["content"]


def create_embedding(gemini_client, text):
    response = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )
    return response.embeddings[0].values


def main():
    text = get_pasted_text()

    if not text:
        print("No text was entered.")
        return

    api_key = getpass("\nPaste Gemini API key (hidden): ").strip()

    if not api_key:
        print("Gemini API key is required.")
        return

    gemini_client = genai.Client(api_key=api_key)

    # Step 1: Split user text into chunks.
    chunks = split_text(text)
    print(f"\nCreated {len(chunks)} chunks.")

    # Step 2: Save Gemini embeddings in ChromaDB.
    chroma_client = chromadb.PersistentClient(path="./chroma_summary_db")

    try:
        chroma_client.delete_collection("user_text")
    except ValueError:
        pass

    collection = chroma_client.create_collection(
        name="user_text",
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=[create_embedding(gemini_client, chunk) for chunk in chunks],
    )

    # Step 3: GPT4All creates a local query for finding key summary content.
    retrieval_query = call_gpt4all(
        """Return only a short search query to find the most important themes,
facts, decisions, and conclusions for summarizing this text:

"""
        + text[:3000]
    ).strip()

    print(f"\nGPT4All retrieval query: {retrieval_query}")

    # Step 4: ChromaDB retrieves relevant chunks.
    results = collection.query(
        query_embeddings=[create_embedding(gemini_client, retrieval_query)],
        n_results=min(6, len(chunks)),
    )

    context = "\n\n".join(
        f"[Source {i + 1}] {chunk}"
        for i, chunk in enumerate(results["documents"][0])
    )

    # Step 5: Gemini writes the final summary.
    summary_prompt = f"""Summarize the following retrieved text.

Include:
- Main topic
- Important facts
- Decisions or conclusions
- Action items, if present

Use only the supplied context.

Context:
{context}
"""

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=summary_prompt,
    )

    print("\n========== RAG SUMMARY ==========\n")
    print(response.text)


if __name__ == "__main__":
    main()