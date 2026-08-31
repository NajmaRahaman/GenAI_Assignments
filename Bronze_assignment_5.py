import hashlib
import os
import re
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path

import chromadb
import ollama
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma")
VECTOR_DB_PATH = Path(__file__).resolve().parent / "vector_db"
MIN_RELEVANCE = 0.05

# with st.sidebar:
#     st.header("Upload Policy PDF")

#     uploaded_file = st.file_uploader(
#         "Upload your policy PDF",
#         type=["pdf"],
#         help="Upload a text-based PDF. Scanned PDFs need OCR before use."
#     )

#     st.divider()
#     st.markdown(
#         "- The uploaded policy is the only knowledge source\n"
#         "- Every answer includes retrieved policy-page citations\n"
#         "- Uncited answers are withheld\n"
#         "- The claims pre-check is non-binding"
#     )

@dataclass
class Evidence:
    page: int
    chunk: int
    text: str
    score: float

    @property
    def citation(self):
        return f"[P{self.page}]"


def extract_chunks(pdf_bytes, chunk_size=900, overlap=150):
    reader = PdfReader(BytesIO(pdf_bytes))
    chunks = []
    chunk_id = 1

    for page_no, page in enumerate(reader.pages, start=1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()

        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()

            if chunk:
                chunks.append(Evidence(page_no, chunk_id, chunk, 0.0))
                chunk_id += 1

            if end >= len(text):
                break

            start = end - overlap

    if not chunks:
        raise ValueError("No readable text found. Upload a text-based PDF, not a scanned image PDF.")

    return chunks


def embed_texts(texts):
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return response["embeddings"]


class PolicyRAG:
    def __init__(self, pdf_bytes):
        self.chunks = extract_chunks(pdf_bytes)
        self.collection = self._build_collection(pdf_bytes)

    def _build_collection(self, pdf_bytes):
        VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))

        collection_name = f"policy_{hashlib.sha256(pdf_bytes).hexdigest()[:12]}"
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        if collection.count() == 0:
            texts = [chunk.text for chunk in self.chunks]
            embeddings = embed_texts(texts)

            collection.add(
                ids=[f"chunk_{i}" for i in range(len(self.chunks))],
                embeddings=embeddings,
                documents=texts,
                metadatas=[
                    {"page": chunk.page, "chunk": chunk.chunk}
                    for chunk in self.chunks
                ],
            )

        return collection

    def retrieve(self, query, top_k=5):
        query_embedding = embed_texts([query])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        matches = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for document, metadata, distance in zip(documents, metadatas, distances):
            score = max(0.0, 1.0 - float(distance))
            if score < MIN_RELEVANCE:
                continue

            page = int(metadata.get("page", 1))
            chunk_no = int(metadata.get("chunk", 1))
            matches.append(Evidence(page, chunk_no, document, float(score)))

        return matches


@st.cache_resource
def load_rag(file_hash, pdf_bytes):
    return PolicyRAG(pdf_bytes)


def build_context(evidence):
    return "\n\n".join(
        f"{item.citation} Policy page {item.page}\n{item.text}"
        for item in evidence
    )


def valid_citations(answer, evidence):
    allowed_pages = {str(item.page) for item in evidence}
    cited_pages = set(re.findall(r"\[P(\d+)\]", answer))

    return bool(cited_pages) and cited_pages.issubset(allowed_pages)


def ask_llm(task, evidence):
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return None, "Add OPENAI_API_KEY to your .env file."

    rules = """
You are a Policy and Claims Copilot.

Use ONLY the supplied POLICY EXCERPTS. Do not use general insurance knowledge,
external information, assumptions, or facts not stated in the excerpts.

Rules:
- Every policy-related statement must include a citation such as [P1].
- Cite only pages present in the supplied excerpts.
- If the policy excerpts are insufficient, say:
  "The supplied policy excerpts do not establish this."
- Preserve exclusions, limits, waiting periods, and conditions.
- A claims pre-check is non-binding. Never approve, deny, or settle a claim.
- Be concise and write clear Markdown.
"""

    try:
        client = OpenAI(api_key=api_key)

        response = client.responses.create(
            model=MODEL,
            input=[
                {"role": "developer", "content": rules},
                {
                    "role": "user",
                    "content": f"TASK:\n{task}\n\nPOLICY EXCERPTS:\n{build_context(evidence)}"
                }
            ],
            max_output_tokens=700
        )

        answer = response.output_text.strip()

        if not valid_citations(answer, evidence):
            return None, "Response withheld because it did not contain valid policy-page citations."

        return answer, None

    except Exception as error:
        return None, f"LLM request failed: {error}"


def show_evidence(evidence):
    st.markdown("### Retrieved Policy Evidence")

    for item in evidence:
        with st.expander(
            f"{item.citation} Policy page {item.page} — relevance {item.score:.0%}"
        ):
            st.write(item.text)


def customer_support(rag):
    st.subheader("Customer Support")

    question = st.text_area(
        "Ask about coverage, limits, exclusions, waiting periods, documents, or claim timelines.",
        placeholder="Example: What documents are needed for an accident-related hospital claim?"
    )

    if st.button("Get Grounded Answer", key="support"):
        evidence = rag.retrieve(question)

        if not evidence:
            st.warning("No relevant policy clause was found. The application will not guess.")
            return

        answer, error = ask_llm(
            f"Answer this policy question: {question}",
            evidence
        )

        if answer:
            st.markdown("### Grounded Answer")
            st.markdown(answer)
        else:
            st.warning(error)

        show_evidence(evidence)


def claim_precheck(rag):
    st.subheader("Claims Pre-Check")

    st.info(
        "This is a non-binding pre-check only. Final approval or denial belongs to the insurer's claims team."
    )

    scenario = st.text_area(
        "Describe the claim scenario",
        placeholder="Example: Emergency hospital treatment after an accident. Ambulance invoice is 4,500."
    )

    col1, col2 = st.columns(2)

    with col1:
        claim_type = st.selectbox(
            "Claim Type",
            ["Hospitalisation", "Accident Treatment", "Emergency Treatment",
             "Ambulance", "Outpatient Treatment", "Other"]
        )
        incident_date = st.date_input("Incident or Treatment Date", value=date.today())
        amount = st.number_input("Claim Amount", min_value=0.0, value=0.0)

    with col2:
        pre_existing = st.checkbox("Possible pre-existing condition")
        planned = st.checkbox("Planned treatment")
        emergency = st.checkbox("Emergency treatment")
        documents = st.text_area(
            "Documents Available",
            placeholder="Example: claim form, invoice, discharge summary, ID"
        )

    if st.button("Run Grounded Pre-Check", key="precheck"):
        if not scenario.strip():
            st.warning("Describe the scenario before running the pre-check.")
            return

        claim_details = f"""
Scenario: {scenario}
Claim type: {claim_type}
Incident/treatment date: {incident_date}
Claim amount: {amount}
Pre-existing condition: {pre_existing}
Planned treatment: {planned}
Emergency treatment: {emergency}
Documents available: {documents or "Not provided"}
"""

        query = (
            f"{claim_type} {scenario} coverage exclusion waiting period "
            "claim documents submission pre-authorisation emergency limit"
        )

        evidence = rag.retrieve(query, top_k=6)

        if not evidence:
            st.warning("No relevant policy clauses were found, so no pre-check was produced.")
            return

        task = f"""
Perform a non-binding claim pre-check using only the policy excerpts.

Claim details:
{claim_details}

Use these headings:
1. Preliminary status
2. Relevant policy conditions
3. Missing documents or information
4. Next steps

Do not make a final claim decision. Cite every policy fact.
"""

        answer, error = ask_llm(task, evidence)

        if answer:
            st.markdown("### Pre-Check Result")
            st.markdown(answer)
        else:
            st.warning(error)

        show_evidence(evidence)


def main():
    st.set_page_config(page_title="Policy & Claims Copilot", page_icon="🛡️")
    st.title("🛡️ Policy & Claims Copilot")
    st.caption("LLM + RAG answers grounded only in the uploaded policy PDF.")

    with st.sidebar:
        st.header("Upload Policy PDF")

        uploaded_file = st.file_uploader(
            "Upload a text-based policy PDF",
            type=["pdf"]
        )

        if os.path.exists("sample_policy.pdf"):
            with open("sample_policy.pdf", "rb") as file:
                st.download_button(
                    "Download Sample Policy PDF",
                    file.read(),
                    file_name="sample_policy.pdf",
                    mime="application/pdf"
                )

        st.divider()
        st.markdown(
            "- Uploaded policy is the only knowledge source\n"
            "- Every answer shows source excerpts\n"
            "- Uncited answers are withheld\n"
            "- Claims pre-check is non-binding"
        )

    if uploaded_file is None:
        st.info("Upload a policy PDF to begin. You can use the supplied fictional sample policy.")
        return

    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    try:
        rag = load_rag(file_hash, pdf_bytes)
        st.success(f"Indexed {len(rag.chunks)} policy excerpts from {uploaded_file.name}.")
    except Exception as error:
        st.error(f"Unable to process PDF: {error}")
        return

    support_tab, precheck_tab = st.tabs(["Customer Support", "Claims Pre-Check"])

    with support_tab:
        customer_support(rag)

    with precheck_tab:
        claim_precheck(rag)


if __name__ == "__main__":
    main()
