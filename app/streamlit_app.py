import streamlit as st
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import ollama
import numpy as np


# ---------------------------------
# VECTOR STORE
# ---------------------------------

class SimpleVectorStore:

    def __init__(self):
        self.items = []

    def insert(self, item_id, text, vector, metadata=None):

        self.items.append({
            "id": item_id,
            "text": text,
            "vector": np.array(vector, dtype=float),
            "metadata": metadata or {}
        })

    def cosine_similarity(self, a, b):

        numerator = np.dot(a, b)

        denominator = (
            np.linalg.norm(a) *
            np.linalg.norm(b)
        )

        if denominator == 0:
            return 0

        return numerator / denominator

    def search(self, query_vector, top_k=3):

        results = []

        for item in self.items:

            score = self.cosine_similarity(
                query_vector,
                item["vector"]
            )

            results.append({
                "text": item["text"],
                "score": score,
                "metadata": item["metadata"]
            })

        results = sorted(
            results,
            key=lambda x: x["score"],
            reverse=True
        )

        return results[:top_k]


# ---------------------------------
# PDF LOADER
# ---------------------------------

def load_pdf(uploaded_file):

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:

        extracted = page.extract_text()

        if extracted:
            text += extracted + "\n"

    return text


# ---------------------------------
# SMART CHUNKING
# ---------------------------------

def smart_chunk_text(
    text,
    chunk_size=120,
    overlap=30
):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(
            " ".join(chunk)
        )

        start += chunk_size - overlap

    return chunks


# ---------------------------------
# LOAD EMBEDDING MODEL
# ---------------------------------

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

model = load_embedding_model()


# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="VectorDB RAG System",
    layout="wide"
)

st.title("🧠 VectorDB RAG System")

st.write(
    "Upload PDFs and ask questions using local AI."
)


# ---------------------------------
# PDF UPLOAD
# ---------------------------------

uploaded_pdf = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_pdf:

    with st.spinner("Processing PDF..."):

        pdf_text = load_pdf(uploaded_pdf)

        chunks = smart_chunk_text(pdf_text)

        embeddings = model.encode(chunks)

        vector_store = SimpleVectorStore()

        for i, chunk in enumerate(chunks):

            vector_store.insert(
                item_id=i,
                text=chunk,
                vector=embeddings[i],
                metadata={
                    "source": uploaded_pdf.name,
                    "chunk_id": i
                }
            )

    st.success("PDF processed successfully.")


    # ---------------------------------
    # QUESTION INPUT
    # ---------------------------------

    question = st.text_input(
        "Ask a question about the PDF"
    )

    if question:

        with st.spinner("Generating answer..."):

            query_embedding = model.encode(question)

            results = vector_store.search(
                query_embedding,
                top_k=3
            )

            context = "\n".join([
                result["text"]
                for result in results
            ])

            prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

Answer:
"""

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

        # ---------------------------------
        # ANSWER
        # ---------------------------------

        st.subheader("Answer")

        st.write(
            response["message"]["content"]
        )

        # ---------------------------------
        # SOURCES
        # ---------------------------------

        st.subheader("Sources")

        for result in results:

            st.write(
                f"""
Source:
{result['metadata']['source']}

Chunk ID:
{result['metadata']['chunk_id']}

Similarity Score:
{float(result['score']):.4f}
"""
            )

            with st.expander("View Retrieved Chunk"):

                st.write(result["text"])