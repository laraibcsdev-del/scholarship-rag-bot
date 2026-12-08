# 🎓 Scholarship & HEC HAT AI Assistant (RAG)

An AI-powered Retrieval-Augmented Generation (RAG) web application that answers questions about the **HEC Higher Education Aptitude Test (HAT)** and the **Stipendium Hungaricum Scholarship Programme** using provided PDF documents.

The application uses semantic search and Google Gemini to generate relevant answers with source citations.

## 🚀 Features

- **Document-Grounded Answers:** Generates answers based on the provided scholarship and HEC HAT documents.
- **Semantic Search:** Finds relevant information using sentence-transformer embeddings.
- **Source Citations:** Displays references to supporting documents.
- **Hallucination Control:** Acknowledges when information is not available in the uploaded documents.
- **PDF Processing:** Extracts and processes information from PDF documents.
- **Re-indexing:** Allows the document index to be rebuilt when new documents are added.
## 🌐 Live Demo

Try the application here:

[Launch Scholarship & HEC HAT AI Assistant](https://scholarship-rag-bot-vwzuzehs564qbkymbdwwjs.streamlit.app/)

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | Web application interface |
| Google Gemini | AI response generation |
| Google GenAI SDK | Gemini API integration |
| Sentence Transformers | Text embeddings |
| NumPy | Vector similarity calculations |
| PyPDF | PDF text extraction |

## 📂 Project Structure

```text
scholarship-rag-bot/
│
├── app.py
├── rag_engine.py
├── indexer.py
├── loader.py
├── requirements.txt
├── README.md
├── chunks.json
├── index_cache.npz
│
├── docs/
│   └── Official scholarship and HEC HAT PDFs
│
└── screenshot/
    ├── scholarship-bot1.png
    └── scholarship-bot2.png
```

## 📸 Application Screenshots

### Scholarship Information
![Scholarship Assistant](screenshot/scholarship-bot1.png)

### Document Requirements
![Document Requirements](screenshot/scholarship-bot2.png)

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/laraibcsdev-del/scholarship-rag-bot.git
cd scholarship-rag-bot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API key

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_api_key_here
```

### 6. Run the application

```bash
streamlit run app.py
```

## 🧠 How It Works

1. **Document Loading:** Reads the provided scholarship and HEC HAT PDF documents.
2. **Text Chunking:** Splits extracted text into smaller overlapping chunks.
3. **Embedding Generation:** Converts text chunks into numerical vectors using Sentence Transformers.
4. **Semantic Retrieval:** Finds the most relevant chunks for a user's question.
5. **Answer Generation:** Sends retrieved information to Google Gemini to generate a grounded response.
6. **Source References:** Displays references to the supporting documents.

## 🎯 Project Objective

The goal of this project is to make scholarship and HEC HAT information easier to access through an AI-powered assistant that provides relevant answers based on available documentation.

---

**Developed as an AI/ML project.**
