import os
from typing import List, Optional
from dotenv import load_dotenv
from openai import OpenAI

# Load .env file (looks in current dir and parent dirs)
load_dotenv()

# Initialize client (will use OPENAI_API_KEY from environment)
_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    """Get or create OpenAI client."""
    global _client
    if _client is None:
        # OpenAI() automatically reads OPENAI_API_KEY from environment
        _client = OpenAI()
    return _client


def get_embedding(text: str, model: str = "text-embedding-3-small") -> List[float]:
    """
    Get embedding vector for a single text.

    Args:
        text: Text to embed
        model: OpenAI embedding model to use

    Returns:
        Embedding vector as list of floats
    """
    client = get_client()

    # Clean and truncate text if needed
    text = text.replace("\n", " ").strip()
    if len(text) > 8000:
        text = text[:8000]

    response = client.embeddings.create(
        input=text,
        model=model
    )

    return response.data[0].embedding


def get_embeddings_batch(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """
    Get embeddings for multiple texts in a single API call.

    Args:
        texts: List of texts to embed
        model: OpenAI embedding model to use

    Returns:
        List of embedding vectors
    """
    client = get_client()

    # Clean texts
    cleaned = [t.replace("\n", " ").strip()[:8000] for t in texts]

    response = client.embeddings.create(
        input=cleaned,
        model=model
    )

    # Sort by index to maintain order
    embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]

    return embeddings
