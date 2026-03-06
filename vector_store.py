"""
database/vector_store.py

ChromaDB vector store wrapper.

Provides a clean interface for:
  - Adding documents
  - Similarity search with MMR
  - Metadata filtering
  - Persistence management
"""

import os
from typing import List, Optional

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from loguru import logger

from config import settings


class VectorStore:
    """
    Wrapper around ChromaDB + LangChain for persistent vector storage.

    Automatically initializes the embedding model and persists the
    collection to disk for reuse across sessions.
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_dir: Optional[str] = None,
    ):
        self.collection_name = collection_name or settings.chroma_collection_name
        self.persist_dir = persist_dir or settings.chroma_persist_dir

        # Ensure persistence directory exists
        os.makedirs(self.persist_dir, exist_ok=True)

        self._embeddings = self._build_embeddings()
        self._db = self._build_db()
        logger.info(
            f"VectorStore initialized: collection='{self.collection_name}', "
            f"persist_dir='{self.persist_dir}'"
        )

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector store.

        Args:
            documents: List of LangChain Document objects with page_content and metadata.
        """
        if not documents:
            logger.warning("add_documents called with empty list.")
            return

        # Filter out empty documents
        valid_docs = [d for d in documents if d.page_content.strip()]
        skipped = len(documents) - len(valid_docs)

        if skipped:
            logger.warning(f"Skipped {skipped} empty document(s).")

        if not valid_docs:
            return

        try:
            self._db.add_documents(valid_docs)
            logger.debug(f"Added {len(valid_docs)} documents to ChromaDB.")
        except Exception as e:
            logger.error(f"Failed to add documents to ChromaDB: {e}")
            raise

    def similarity_search(
        self,
        query: str,
        k: int = 8,
        filter_metadata: Optional[dict] = None,
    ) -> List[Document]:
        """
        Perform similarity search with optional MMR for diversity.

        Args:
            query: Natural language query.
            k: Number of results to return.
            filter_metadata: Optional Chroma metadata filter.

        Returns:
            List of relevant Documents.
        """
        try:
            kwargs = {"k": k}
            if filter_metadata:
                kwargs["filter"] = filter_metadata

            results = self._db.similarity_search(query, **kwargs)
            logger.debug(f"Similarity search for '{query[:50]}...' returned {len(results)} results.")
            return results
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []

    def mmr_search(
        self,
        query: str,
        k: int = 8,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ) -> List[Document]:
        """
        Maximal Marginal Relevance search — balances relevance with diversity.

        Useful when you want varied coverage of the document corpus.

        Args:
            query: Natural language query.
            k: Number of final results.
            fetch_k: Candidate pool size before MMR re-ranking.
            lambda_mult: 0.0 = max diversity, 1.0 = max relevance.

        Returns:
            List of diverse, relevant Documents.
        """
        try:
            results = self._db.max_marginal_relevance_search(
                query, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult
            )
            logger.debug(f"MMR search returned {len(results)} results.")
            return results
        except Exception as e:
            logger.warning(f"MMR search failed, falling back to similarity: {e}")
            return self.similarity_search(query, k=k)

    def count(self) -> int:
        """Return total number of documents in the collection."""
        try:
            client = chromadb.PersistentClient(path=self.persist_dir)
            collection = client.get_or_create_collection(self.collection_name)
            return collection.count()
        except Exception:
            return 0

    def reset(self) -> None:
        """Delete all documents from the collection."""
        try:
            client = chromadb.PersistentClient(path=self.persist_dir)
            client.delete_collection(self.collection_name)
            # Rebuild empty collection
            self._db = self._build_db()
            logger.info(f"Collection '{self.collection_name}' reset.")
        except Exception as e:
            logger.error(f"Failed to reset collection: {e}")
            raise

    def as_retriever(self, search_type: str = "mmr", k: int = 8):
        """
        Return a LangChain retriever interface for use in chains.

        Args:
            search_type: 'similarity' or 'mmr'
            k: Number of results.
        """
        return self._db.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k},
        )

    # ─────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────

    def _build_embeddings(self) -> OpenAIEmbeddings:
        """Initialize the OpenAI embedding model."""
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_base_url,
        )

    def _build_db(self) -> Chroma:
        """Build or load the ChromaDB Chroma instance."""
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=self._embeddings,
            persist_directory=self.persist_dir,
        )
