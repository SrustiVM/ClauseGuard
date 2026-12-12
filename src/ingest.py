
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings


def load_pdfs(raw_dir: Path | None = None) -> list[Document]:
    """Load all PDF files page by page."""

    directory = raw_dir or settings.raw_data_dir

    if not directory.exists():
        raise FileNotFoundError(
            f"PDF directory does not exist: {directory}"
        )

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {directory}"
        )

    all_documents = []

    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path.name}")

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        for page in pages:
            page.metadata["source_file"] = pdf_path.name
            page.metadata["page_number"] = (
                page.metadata.get("page", 0) + 1
            )

        all_documents.extend(pages)

        print(f"Pages extracted: {len(pages)}")

    print(f"\nTotal pages loaded: {len(all_documents)}")

    return all_documents


def is_section_heading(line: str) -> bool:
    """Identify likely regulatory section headings."""

    line = line.strip()

    if not line or "..." in line:
        return False

    # Chapter and Part headings
    if re.match(
        r"^(CHAPTER|PART)\s+[IVX]+(?:\s*[-:].*)?$",
        line,
        re.IGNORECASE,
    ):
        return True

    # Numbered headings such as:
    # 3. Applicability
    # 4. Definitions
    # Avoid clause text such as:
    # 2. (1) In these regulations...
    if re.match(
        r"^\d+\.\s+[A-Z][A-Za-z][^()]{0,100}$",
        line,
    ):
        return True

    return False


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """
    Split page documents into smaller chunks while preserving
    source metadata and likely section headings.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for document in documents:
        current_section = "Introduction"

        lines = document.page_content.splitlines()
        section_text = []

        for line in lines:
            line = line.strip()

            if not line:
                continue

            if is_section_heading(line):
                current_section = line

            section_text.append(line)

        cleaned_text = "\n".join(section_text)

        if not cleaned_text.strip():
            continue

        page_chunks = splitter.split_text(cleaned_text)

        for index, chunk_text in enumerate(page_chunks):
            metadata = {
                "source_file": document.metadata["source_file"],
                "page_number": document.metadata["page_number"],
                "section_title": current_section,
                "chunk_id": (
                    f"{document.metadata['source_file']}_"
                    f"{document.metadata['page_number']}_{index}"
                ),
            }

            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata=metadata,
                )
            )

    return chunks
