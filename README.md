# Scholarship & HEC HAT AI Assistant (RAG)

A Retrieval-Augmented Generation (RAG) web application that answers questions about the **HEC Higher Education Aptitude Test (HAT)** and the **Stipendium Hungaricum Scholarship** using official PDF documentation, complete with inline citations and collapsible source references.

## Live Demo
🔗 **[Launch Live App](https://your-app-name.streamlit.app)** *(Update this link with your public Streamlit Community Cloud URL once deployed)*

## Features
- **Grounded Q&A:** Answers strictly from indexed official PDFs and refuses to hallucinate out-of-scope details.
- **Semantic Search:** Chunks PDF pages with overlap and computes dense vector embeddings locally using `sentence-transformers` (`all-MiniLM-L6-v2`).
- **Transparent Citations:** Maps every answer back to exact source files, page numbers, similarity scores, and official URLs.
- **One-Click Re-Indexing:** Rebuild the vector index directly from the sidebar whenever new documents are added to `docs/`.

## Tech Stack
- **Frontend:** Streamlit
- **LLM:** Google Gemini (`gemini-3.5-flash-lite`) via `google-genai`
- **Embeddings & Search:** `sentence-transformers` + `NumPy` cosine similarity
- **Document Parsing:** `pypdf`

## Project Structure
```text
scholarship-rag-bot/
├── app.py               # Streamlit chat interface & source expander
├── rag_engine.py        # Vector retrieval + Gemini response generation
├── indexer.py           # Embedding generation & index caching
├── loader.py            # PDF text extraction & overlapping chunker
├── docs/                # Official HAT & Stipendium Hungaricum PDFs
├── requirements.txt     # Python dependencies
└── .gitignore           # Excludes venv/, .env, and cache files
