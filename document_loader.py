"""
ingestion/document_loader.py

Multi-format document loader supporting:
  - Plain text (.txt)
  - Markdown (.md)
  - PDF (.pdf)
  - Word documents (.docx)
  - CSV files (.csv)
  - HTML / Notion exports (.html)

Returns a list of LangChain Document objects with rich metadata.
"""

import csv
import io
import os
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from loguru import logger

from config import settings


class DocumentLoader:
    """Loads documents from various file formats into LangChain Documents."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".csv", ".html"}

    def load_file(self, file_path: str) -> List[Document]:
        """
        Load a single file and return a list of Documents.

        Args:
            file_path: Path to the file to load.

        Returns:
            List of LangChain Document objects.

        Raises:
            ValueError: If the file type is not supported.
            FileNotFoundError: If the file does not exist.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Supported: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )

        logger.info(f"Loading {ext.upper()} file: {path.name}")

        loaders = {
            ".txt": self._load_text,
            ".md": self._load_text,
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".csv": self._load_csv,
            ".html": self._load_html,
        }

        docs = loaders[ext](str(path))

        # Attach shared metadata
        for doc in docs:
            doc.metadata.update(
                {
                    "source_file": path.name,
                    "file_type": ext.lstrip("."),
                    "file_size_bytes": path.stat().st_size,
                }
            )

        logger.info(f"Loaded {len(docs)} document chunk(s) from {path.name}")
        return docs

    def load_bytes(
        self, content: bytes, filename: str, mime_type: Optional[str] = None
    ) -> List[Document]:
        """
        Load a document from raw bytes (used by FastAPI file upload handler).

        Args:
            content: Raw file bytes.
            filename: Original filename (used to determine type).
            mime_type: Optional MIME type hint.

        Returns:
            List of LangChain Document objects.
        """
        ext = Path(filename).suffix.lower()

        if ext == ".pdf":
            return self._load_pdf_bytes(content, filename)
        elif ext == ".docx":
            return self._load_docx_bytes(content, filename)
        elif ext == ".csv":
            return self._load_csv_bytes(content, filename)
        elif ext in (".html", ".htm"):
            return self._load_html_bytes(content, filename)
        elif ext in (".txt", ".md"):
            text = content.decode("utf-8", errors="replace")
            return [
                Document(
                    page_content=text,
                    metadata={"source_file": filename, "file_type": ext.lstrip(".")},
                )
            ]
        else:
            # Attempt to decode as plain text as a fallback
            try:
                text = content.decode("utf-8", errors="replace")
                return [
                    Document(
                        page_content=text,
                        metadata={
                            "source_file": filename,
                            "file_type": "unknown",
                        },
                    )
                ]
            except Exception as e:
                raise ValueError(f"Cannot load file '{filename}': {e}")

    def load_directory(self, directory: str) -> List[Document]:
        """
        Recursively load all supported documents from a directory.

        Args:
            directory: Path to the directory.

        Returns:
            Combined list of Documents from all files.
        """
        dir_path = Path(directory)
        all_docs: List[Document] = []

        for file_path in dir_path.rglob("*"):
            if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    docs = self.load_file(str(file_path))
                    all_docs.extend(docs)
                except Exception as e:
                    logger.warning(f"Skipping {file_path.name}: {e}")

        logger.info(f"Loaded {len(all_docs)} total documents from {directory}")
        return all_docs

    # ─────────────────────────────────────────────────────────────────
    # Private loaders — file-path variants
    # ─────────────────────────────────────────────────────────────────

    def _load_text(self, file_path: str) -> List[Document]:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        return [Document(page_content=text, metadata={"loader": "text"})]

    def _load_pdf(self, file_path: str) -> List[Document]:
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("Install pypdf: pip install pypdf")

        reader = PdfReader(file_path)
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"loader": "pdf", "page_number": i + 1},
                    )
                )
        return docs if docs else [Document(page_content="", metadata={"loader": "pdf"})]

    def _load_docx(self, file_path: str) -> List[Document]:
        try:
            import docx
        except ImportError:
            raise ImportError("Install python-docx: pip install python-docx")

        doc = docx.Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = "\n\n".join(paragraphs)

        # Also extract tables
        table_texts = []
        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(" | ".join(cells))
            table_texts.append("\n".join(rows))

        if table_texts:
            text += "\n\n--- Tables ---\n" + "\n\n".join(table_texts)

        return [Document(page_content=text, metadata={"loader": "docx"})]

    def _load_csv(self, file_path: str) -> List[Document]:
        docs = []
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if not rows:
            return [Document(page_content="Empty CSV file.", metadata={"loader": "csv"})]

        # Create a summary document
        headers = list(rows[0].keys())
        summary = f"CSV file with {len(rows)} rows and {len(headers)} columns.\n"
        summary += f"Columns: {', '.join(headers)}\n\n"

        # Add sample rows (first 50 for context)
        sample = rows[:50]
        for row in sample:
            row_text = " | ".join(f"{k}: {v}" for k, v in row.items())
            summary += row_text + "\n"

        docs.append(
            Document(
                page_content=summary,
                metadata={"loader": "csv", "total_rows": len(rows)},
            )
        )
        return docs

    def _load_html(self, file_path: str) -> List[Document]:
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("Install beautifulsoup4: pip install beautifulsoup4")

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            html_content = f.read()

        soup = BeautifulSoup(html_content, "lxml")

        # Remove script/style tags
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        # Collapse excessive whitespace
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = "\n".join(lines)

        return [Document(page_content=text, metadata={"loader": "html"})]

    # ─────────────────────────────────────────────────────────────────
    # Private loaders — bytes variants (for FastAPI uploads)
    # ─────────────────────────────────────────────────────────────────

    def _load_pdf_bytes(self, content: bytes, filename: str) -> List[Document]:
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("Install pypdf: pip install pypdf")

        reader = PdfReader(io.BytesIO(content))
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source_file": filename,
                            "loader": "pdf",
                            "page_number": i + 1,
                        },
                    )
                )
        return docs or [
            Document(
                page_content="",
                metadata={"source_file": filename, "loader": "pdf"},
            )
        ]

    def _load_docx_bytes(self, content: bytes, filename: str) -> List[Document]:
        try:
            import docx
        except ImportError:
            raise ImportError("Install python-docx: pip install python-docx")

        doc = docx.Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = "\n\n".join(paragraphs)
        return [
            Document(
                page_content=text,
                metadata={"source_file": filename, "loader": "docx"},
            )
        ]

    def _load_csv_bytes(self, content: bytes, filename: str) -> List[Document]:
        text = content.decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)

        if not rows:
            return [
                Document(
                    page_content="Empty CSV.",
                    metadata={"source_file": filename, "loader": "csv"},
                )
            ]

        headers = list(rows[0].keys())
        summary = f"CSV operational log: {len(rows)} rows, columns: {', '.join(headers)}\n\n"
        for row in rows[:50]:
            summary += " | ".join(f"{k}: {v}" for k, v in row.items()) + "\n"

        return [
            Document(
                page_content=summary,
                metadata={
                    "source_file": filename,
                    "loader": "csv",
                    "total_rows": len(rows),
                },
            )
        ]

    def _load_html_bytes(self, content: bytes, filename: str) -> List[Document]:
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("Install beautifulsoup4: pip install beautifulsoup4")

        soup = BeautifulSoup(content.decode("utf-8", errors="replace"), "lxml")
        for tag in soup(["script", "style"]):
            tag.decompose()
        lines = [
            line.strip()
            for line in soup.get_text(separator="\n").splitlines()
            if line.strip()
        ]
        return [
            Document(
                page_content="\n".join(lines),
                metadata={"source_file": filename, "loader": "html"},
            )
        ]
