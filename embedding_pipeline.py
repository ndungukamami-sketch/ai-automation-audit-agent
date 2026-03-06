"""
ingestion/embedding_pipeline.py

Handles text chunking and embedding into ChromaDB.

Pipeline:
  Documents → RecursiveCharacterTextSplitter → OpenAI Embeddings → ChromaDB
"""

from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from loguru import logger

from config import settings
from database.vector_store import VectorStore


class EmbeddingPipeline:
    """
    Chunks documents and stores embeddings in the vector database.

    Usage:
        pipeline = EmbeddingPipeline()
        pipeline.embed_documents(docs)
        results = pipeline.search("manual data entry process")
    """

    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vector_store = vector_store or VectorStore()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )

    def embed_documents(self, documents: List[Document]) -> int:
        """
        Chunk and embed a list of Documents into the vector store.

        Args:
            documents: List of LangChain Document objects.

        Returns:
            Number of chunks successfully embedded.
        """
        if not documents:
            logger.warning("No documents provided for embedding.")
            return 0

        logger.info(f"Processing {len(documents)} document(s) for embedding...")

        # Split into chunks
        chunks = self._chunk_documents(documents)
        logger.info(f"Created {len(chunks)} chunk(s) from {len(documents)} document(s)")

        if not chunks:
            logger.warning("No chunks created — documents may be empty.")
            return 0

        # Store in vector database
        self.vector_store.add_documents(chunks)
        logger.info(f"Successfully embedded {len(chunks)} chunks into ChromaDB")

        return len(chunks)

    def embed_bytes(
        self, content: bytes, filename: str, mime_type: Optional[str] = None
    ) -> int:
        """
        Convenience method: load bytes, then embed.

        Args:
            content: Raw file bytes.
            filename: Original filename.
            mime_type: Optional MIME type.

        Returns:
            Number of chunks embedded.
        """
        from ingestion.document_loader import DocumentLoader

        loader = DocumentLoader()
        docs = loader.load_bytes(content, filename, mime_type)
        return self.embed_documents(docs)

    def search(
        self,
        query: str,
        k: int = None,
        filter_metadata: Optional[dict] = None,
    ) -> List[Document]:
        """
        Search the vector store for relevant document chunks.

        Args:
            query: Natural language query string.
            k: Number of results to return (defaults to settings.max_retrieval_docs).
            filter_metadata: Optional ChromaDB metadata filter dict.

        Returns:
            List of relevant Document objects.
        """
        k = k or settings.max_retrieval_docs
        return self.vector_store.similarity_search(
            query=query, k=k, filter_metadata=filter_metadata
        )

    def reset(self) -> None:
        """Clear all documents from the vector store."""
        self.vector_store.reset()
        logger.info("Vector store cleared.")

    def get_document_count(self) -> int:
        """Return the number of documents currently in the vector store."""
        return self.vector_store.count()

    # ─────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────

    def _chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller, overlapping chunks.
        Preserves and enriches metadata from source documents.
        """
        all_chunks: List[Document] = []

        for doc in documents:
            if not doc.page_content.strip():
                continue

            # Clean text before chunking
            cleaned_text = self._clean_text(doc.page_content)

            chunks = self.text_splitter.create_documents(
                texts=[cleaned_text],
                metadatas=[doc.metadata.copy()],
            )

            # Enrich chunk metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = i
                chunk.metadata["total_chunks"] = len(chunks)
                chunk.metadata["char_count"] = len(chunk.page_content)

            all_chunks.extend(chunks)

        return all_chunks

    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text before chunking.
        - Collapse excessive whitespace
        - Remove null bytes
        - Normalize line endings
        """
        # Remove null bytes
        text = text.replace("\x00", "")
        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse more than 3 consecutive newlines
        import re
        text = re.sub(r"\n{4,}", "\n\n\n", text)
        # Collapse excessive spaces (but not newlines)
        text = re.sub(r"[ \t]{3,}", "  ", text)
        return text.strip()
