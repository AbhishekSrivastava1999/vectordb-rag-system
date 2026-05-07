# VectorDB RAG System

A local Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, Ollama, and SentenceTransformers for semantic document retrieval and contextual question answering from PDF documents.

The system processes uploaded PDFs, converts document chunks into vector embeddings, retrieves semantically relevant context using cosine similarity search, and generates responses using a locally hosted LLM through Ollama.

---

## Project Overview

This project was built to better understand how modern AI systems combine semantic retrieval with large language models to generate responses grounded in external documents instead of relying entirely on model memory.

The application implements a complete local RAG pipeline including:
- PDF ingestion
- semantic chunking
- vector embeddings
- cosine similarity retrieval
- contextual response generation
- citation-aware retrieval

---

## Features

- PDF document ingestion
- Semantic search using vector embeddings
- Retrieval-Augmented Generation (RAG)
- Local LLM inference using Ollama
- Citation-aware responses
- Retrieved chunk inspection
- Smart chunking with overlap
- Interactive Streamlit interface
- Fully local workflow

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| UI | Streamlit |
| LLM Runtime | Ollama |
| Model | Llama 3.2 |
| Embeddings | SentenceTransformers |
| PDF Parsing | PyPDF |
| Numerical Operations | NumPy |

---

## System Architecture

```text
PDF Upload
    ↓
Text Extraction
    ↓
Document Chunking
    ↓
Sentence Embeddings
    ↓
Vector Store
    ↓
Semantic Retrieval
    ↓
Context Injection
    ↓
Ollama (Llama 3.2)
    ↓
Generated Response + Citations
```

---

## Application Preview

### Homepage

Main Streamlit interface for document upload and semantic querying.

![Homepage](screenshots/01_homepage.png)

---

### PDF Upload Workflow

PDF processed into overlapping semantic chunks and vector embeddings.

![PDF Upload](screenshots/02_pdf_uploaded.png)

---

### Retrieval-Augmented Response

Response generated using retrieved document context and similarity-based retrieval.

![RAG Response](screenshots/03_rag_response.png)

---

### Development Notebook

Notebook used to build the retrieval pipeline, embeddings workflow, and citation-aware response system.

![Notebook](screenshots/04_rag_pipeline_notebook.png)

---

## Project Structure

```bash
personal-vectordb-rag-python/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── ai_notes.pdf
│
├── notebooks/
│   └── vectordb_rag_build.ipynb
│
├── screenshots/
│   ├── 01_homepage.png
│   ├── 02_pdf_uploaded.png
│   ├── 03_rag_response.png
│   └── 04_rag_pipeline_notebook.png
│
├── README.md
└── requirements.txt
```

---

## Retrieval Pipeline

1. PDF text is extracted using PyPDF
2. Documents are split into overlapping chunks
3. SentenceTransformers generates embeddings for each chunk
4. Embeddings are stored in a custom vector store
5. User queries are converted into embeddings
6. Cosine similarity retrieves the most relevant chunks
7. Retrieved context is passed into the local LLM
8. Ollama generates a response using retrieved context
9. Retrieved chunks and similarity scores are displayed as citations

---

## Example Queries

- What is logistic regression?
- Explain deep learning
- What libraries are used for machine learning?
- Explain neural networks
- What is semantic search?

---

## Running the Project Locally

### 1. Clone the Repository

```bash
git clone <your-repository-link>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Ollama

Download Ollama:

```text
https://ollama.com/download
```

Pull the required model:

```bash
ollama pull llama3.2
```

### 4. Launch the Application

```bash
streamlit run app/streamlit_app.py
```

---

## Concepts Demonstrated

- Retrieval-Augmented Generation (RAG)
- Semantic Search
- Vector Embeddings
- Cosine Similarity
- Local LLM Inference
- Prompt Grounding
- Citation-aware Retrieval
- NLP Pipeline Design

---

## Future Improvements

- FAISS vector database integration
- Multi-document retrieval
- Persistent vector storage
- Chat history support
- Hybrid search
- Streaming responses
- Cloud deployment

---

## Author

**Abhishek Srivastava**

- LinkedIn: https://linkedin.com/in/abhishek-srivastava1999
- GitHub: https://github.com/AbhishekSrivastava1999