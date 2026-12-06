"""Local CPU Embeddings Service.

=============================================================================
LOCAL CPU EMBEDDING ARCHITECTURE:
=============================================================================
Why Local Embeddings:
1. Immunity to LLM Outages: When Gemini returns HTTP 503 (high demand) or
   hits rate limits, vector retrieval continues functioning normally without
   any service disruption.
2. Zero API Cost: Local CPU embeddings cost $0 per query or ingestion.
3. Sub-10ms Retrieval Latency: Generates dense semantic representations
   locally on the host CPU without outbound HTTP latency.
4. Privacy & Compliance: Document chunks stay within the local environment
   during similarity computation.

Installation and First-Time Model Download:
- Installation:
    pip install chromadb sentence-transformers
- First-Time Model Download:
    The service defaults to 'all-MiniLM-L6-v2' (producing 384-dimensional dense vectors).
    On its very first execution, the model weights (~79.3 MB) are automatically
    downloaded and cached to disk:
      - Chroma ONNX cache: %USERPROFILE%\\.cache\\chroma\\onnx_models\\all-MiniLM-L6-v2\\
      - Hugging Face cache: %USERPROFILE%\\.cache\\huggingface\\hub\\
    Once downloaded, the model operates completely offline on CPU with no network
    dependency or external API keys.
=============================================================================
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Optional

from backend.app.config import get_settings
from backend.app.exceptions import ConfigurationError, LLMError

logger = logging.getLogger(__name__)


class BaseEmbeddingService(ABC):
    """Abstract interface for document and query vector embeddings."""

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embeds a single query string into a dense vector."""
        pass

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a batch of document strings into dense vectors."""
        pass


class LocalEmbeddingService(BaseEmbeddingService):
    """Local CPU embedding service using all-MiniLM-L6-v2 via ONNX / SentenceTransformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._ef = None
        self._st_model = None
        self._init_model()

    def _init_model(self) -> None:
        """Initializes the local embedding model on CPU."""
        # 1. Attempt SentenceTransformer if installed
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer model '%s' on CPU...", self.model_name)
            self._st_model = SentenceTransformer(self.model_name, device="cpu")
            return
        except ImportError:
            pass
        except Exception as e:
            logger.warning("Could not load sentence_transformers (%s), falling back to Chroma ONNX MiniLM.", e)

        # 2. Use ChromaDB's ONNX-based all-MiniLM-L6-v2 (runs on onnxruntime, no PyTorch needed)
        try:
            import chromadb.utils.embedding_functions as ef
            logger.info("Using ChromaDB ONNX MiniLM embedding function (CPU)...")
            self._ef = ef.DefaultEmbeddingFunction()
        except Exception as e:
            raise ConfigurationError(
                f"Failed to initialize local embedding model '{self.model_name}'. "
                "Ensure chromadb or sentence-transformers is installed. Error: " + str(e)
            ) from e

    def embed_query(self, text: str) -> List[float]:
        """Generates embedding for a single text string."""
        if self._st_model is not None:
            emb = self._st_model.encode(text, convert_to_numpy=True).tolist()
            return [float(x) for x in emb]
        elif self._ef is not None:
            results = self._ef([text])
            return [float(x) for x in results[0]]
        raise RuntimeError("No local embedding model initialized.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generates embeddings for a batch of text chunks."""
        if not texts:
            return []
        if self._st_model is not None:
            embs = self._st_model.encode(texts, convert_to_numpy=True, batch_size=32).tolist()
            return [[float(x) for x in emb] for emb in embs]
        elif self._ef is not None:
            results = self._ef(texts)
            return [[float(x) for x in emb] for emb in results]
        raise RuntimeError("No local embedding model initialized.")


class GeminiEmbeddingService(BaseEmbeddingService):
    """Cloud-based embedding service using Google Gemini's text-embedding-004."""

    def __init__(self, model_name: str = "models/text-embedding-004", api_key: Optional[str] = None):
        settings = get_settings()
        self.model_name = model_name
        self.api_key = api_key or settings.gemini_api_key
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise ConfigurationError("GEMINI_API_KEY required for GeminiEmbeddingService.")

        from google import genai
        self.client = genai.Client(api_key=self.api_key)

    def embed_query(self, text: str) -> List[float]:
        try:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=text,
            )
            # Newer SDK structure
            embedding = response.embeddings[0].values
            return [float(x) for x in embedding]
        except Exception as e:
            raise LLMError(f"Gemini embed_query failed: {e}") from e

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            response = self.client.models.embed_content(
                model=self.model_name,
                contents=texts,
            )
            return [[float(x) for x in emb.values] for emb in response.embeddings]
        except Exception as e:
            raise LLMError(f"Gemini embed_documents failed: {e}") from e


_embedding_service_instance: Optional[BaseEmbeddingService] = None


def get_embedding_service(force_new: bool = False) -> BaseEmbeddingService:
    """Returns singleton instance of the configured embedding service."""
    global _embedding_service_instance
    if _embedding_service_instance is None or force_new:
        settings = get_settings()
        provider = settings.embedding_provider.lower()

        if provider == "local":
            logger.info("Initializing Local CPU Embedding Service ('%s')", settings.embedding_model)
            _embedding_service_instance = LocalEmbeddingService(model_name=settings.embedding_model)
        elif provider == "gemini":
            logger.info("Initializing Gemini Cloud Embedding Service ('%s')", settings.embedding_model)
            _embedding_service_instance = GeminiEmbeddingService(model_name=settings.embedding_model)
        else:
            raise ConfigurationError(f"Unsupported EMBEDDING_PROVIDER '{provider}'. Must be 'local' or 'gemini'.")

    return _embedding_service_instance

