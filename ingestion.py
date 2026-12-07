"""Load PDF, HTML, DOCX, TXT/MD/CSV/JSON/XML and images into Documents."""
from pathlib import Path
import re
from langchain_core.documents import Document

def clean_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()

def load_pdf(path, enable_ocr=True, ocr_language="eng"):
    from pypdf import PdfReader
    docs = []
    reader = PdfReader(str(path))
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text(extraction_mode="layout") or ""
        if not text.strip() and enable_ocr:
            try:
                from pdf2image import convert_from_path
                import pytesseract
                image = convert_from_path(str(path), first_page=page_no, last_page=page_no)[0]
                text = pytesseract.image_to_string(image, lang=ocr_language)
            except Exception as exc:
                raise RuntimeError(
                    "OCR fallback failed. Install Tesseract and Poppler, and "
                    "the Python packages pytesseract/pdf2image. " + str(exc)
                ) from exc
        text = clean_text(text)
        if text:
            docs.append(Document(page_content=text, metadata={
                "source": str(path), "file_type": "pdf", "page": page_no
            }))
    return docs

def load_html(path):
    from bs4 import BeautifulSoup
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    text = clean_text(soup.get_text(" ", strip=True))
    return [Document(page_content=text, metadata={
        "source": str(path), "file_type": "html", "title": title
    })] if text else []

def load_docx(path):
    from docx import Document as DocxReader
    parsed = DocxReader(str(path))
    text = clean_text("\n".join(p.text for p in parsed.paragraphs if p.text.strip()))
    return [Document(page_content=text, metadata={
        "source": str(path), "file_type": "docx"
    })] if text else []

def load_text_file(path):
    text = clean_text(Path(path).read_text(encoding="utf-8", errors="ignore"))
    return [Document(page_content=text, metadata={
        "source": str(path), "file_type": Path(path).suffix.lower().lstrip(".")
    })] if text else []

def load_image_ocr(path, language="eng"):
    from PIL import Image
    import pytesseract
    text = clean_text(pytesseract.image_to_string(Image.open(path), lang=language))
    return [Document(page_content=text, metadata={
        "source": str(path), "file_type": "image", "ocr": True
    })] if text else []

def load_file(path, enable_ocr=True, ocr_language="eng"):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path, enable_ocr, ocr_language)
    if ext in {".html", ".htm"}:
        return load_html(path)
    if ext == ".docx":
        return load_docx(path)
    if ext in {".txt", ".md", ".csv", ".json", ".xml"}:
        return load_text_file(path)
    if ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        return load_image_ocr(path, ocr_language)
    raise ValueError(f"Unsupported file type: {ext}")

def load_documents(paths, enable_ocr=True, ocr_language="eng"):
    """Load multiple files. Returns one Document per page/file."""
    documents = []
    for path in paths:
        documents.extend(load_file(path, enable_ocr, ocr_language))
    if not documents:
        raise ValueError("No text could be extracted from the supplied files.")
    return documents
