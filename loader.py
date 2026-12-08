from pathlib import Path
from pypdf import PdfReader


def load_sources(sources_path: Path) -> dict[str, dict[str, str]]:
    sources: dict[str, dict[str, str]] = {}
    if not sources_path.exists():
        return sources

    for raw_line in sources_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 3:
            filename, url, saved_date = parts[0], parts[1], parts[2]
            sources[filename] = {"url": url, "saved_date": saved_date}
    return sources


def load_documents(docs_dir: Path = Path("docs")) -> list[dict]:
    sources = load_sources(docs_dir / "SOURCES.txt")
    records: list[dict] = []

    for pdf_path in sorted(docs_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        meta = sources.get(pdf_path.name, {"url": "N/A", "saved_date": "N/A"})

        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            records.append(
                {
                    "source_file": pdf_path.name,
                    "page": page_num,
                    "url": meta["url"],
                    "saved_date": meta["saved_date"],
                    "text": text,
                }
            )

    return records


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} pages across PDFs in docs/")
    by_file: dict[str, int] = {}
    for item in docs:
        by_file[item["source_file"]] = by_file.get(item["source_file"], 0) + 1
    for fname, count in by_file.items():
        print(f"  - {fname}: {count} pages")
