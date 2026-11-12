import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

MIN_PAGE_CHARS = 30  # ignore les pages vides / images seules


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(\w)", r"\1", text)      # mots coupés en fin de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chapter_title(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip()


def load_pdf(path: Path, course: str) -> list[Document]:
    pages = PyPDFLoader(str(path)).load()
    chapter = chapter_title(path)
    docs = []
    for page in pages:
        text = clean_text(page.page_content)
        if len(text) < MIN_PAGE_CHARS:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "doc_id": f"{course}/{path.stem}",
                    "course": course,
                    "chapter": chapter,
                    "source": path.name,
                    "page": page.metadata.get("page", 0) + 1,
                },
            )
        )
    return docs


def load_corpus(raw_dir: str | Path) -> list[Document]:
    raw_dir = Path(raw_dir)
    docs: list[Document] = []
    for course_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for pdf in sorted(course_dir.glob("*.pdf")):
            docs.extend(load_pdf(pdf, course=course_dir.name))
    return docs