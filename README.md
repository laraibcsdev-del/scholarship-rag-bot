# 🎓 Scholarship & HAT Assistant (RAG)

An unofficial assistant that answers questions about the **Stipendium Hungaricum scholarship (Pakistan)** and the **HEC HAT** requirements, using saved copies of the official HEC pages. Every answer lists the source file and page, and the bot says so when the documents don't cover a question.

> **Unofficial student project, not affiliated with HEC.** The documents are for the 2026 intake (saved 2026-12-09). Rules, dates and deadlines change every cycle, so always confirm on [hec.gov.pk](https://www.hec.gov.pk) and the official Stipendium Hungaricum site.

## 🌐 Live demo
[Launch the assistant](https://scholarship-rag-bot-vwzuzehs564qbkymbdwwjs.streamlit.app/)

The demo runs on a free host, so it may be asleep. Click the wake-up button and wait a minute.

![Answer with sources](screenshot/bot--1.png)
![Question outside the documents](screenshot/bot--2.png)

## What it can and can't do
- **Can:** answer from three HEC pages (eligibility, how to apply, FAQs), such as the minimum HAT/USAT score, validity, required documents and process steps.
- **Can't:** advise on universities, give grade cut-offs the documents don't state, or know anything after the saved date.

## How it works
1. Reads the saved PDFs and splits each page's text into chunks, keeping the file name and page number.
2. Converts chunks into embeddings (sentence-transformers) and finds the closest chunks to the question.
3. Sends the top 6 chunks to Google Gemini with strict rules: use only the provided text, otherwise say the documents don't cover it.
4. The code, not the model, adds the list of source files and pages, plus a fixed reminder to confirm dates officially.

## Design decisions
- **Sources are added by code**, so a citation can't be invented by the model.
- **Temperature 0** for steadier answers.
- **The public index holds only HEC's scholarship pages.** I kept the HAT sample papers out of the public repo because I haven't confirmed that republishing them is allowed.

## Tested
- The minimum HAT score (answered from the documents, with validity and cut-off date)
- A grade requirement that isn't in the documents (declines)
- "Which university is best for AI?" (declines)

## Known limitations
- Covers only three saved pages for the 2026 intake.
- Not a replacement for the official call. Deadlines and rules must be checked on the official sites.
- Answers come from retrieved text, so a question the search misses can get a "not covered" reply even if the information exists.

## Planned
- A HAT practice mode using questions I write and verify myself.

## Run locally
```bash
git clone https://github.com/laraibcsdev-del/scholarship-rag-bot.git
cd scholarship-rag-bot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Create a `.env` file containing `GEMINI_API_KEY=your_key_here`, then run:
```bash
streamlit run app.py
```

## Project structure
```text
app.py             Streamlit interface
rag_engine.py      Retrieval and answer generation
indexer.py         Builds the embedding index
loader.py          Reads the PDFs
chunks.json        Text chunks with source metadata
index_cache.npz    Saved embeddings
docs/              Three HEC scholarship PDFs and SOURCES.txt
screenshot/        Demo screenshots
```

## Tech
Python, Streamlit, Google Gemini (google-genai), sentence-transformers, NumPy, PyPDF

## Author
Laraib Fatima, Computer Science graduate (FAST). [LinkedIn](www.linkedin.com/in/laraib-fatima-8a0900405)
