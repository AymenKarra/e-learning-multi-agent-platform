from typing import List, Dict, Any, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class SimpleRetriever:
    """
    Simple RAG retriever using ChromaDB.

    Stores educational content (courses, articles, etc.)
    and retrieves relevant content based on queries.
    """

    def __init__(self, persist_dir: str = "./data/chroma"):
        """
        Initialize the retriever.

        Args:
            persist_dir: Directory to persist ChromaDB data
        """
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Create or get collection for educational content
        self.collection = self.client.get_or_create_collection(
            name="educational_content",
            metadata={"description": "Educational resources for e-learning"}
        )

        # OpenAI client for embeddings
        self.openai = OpenAI()

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text using OpenAI."""
        response = self.openai.embeddings.create(
            input=text.replace("\n", " ").strip()[:8000],
            model="text-embedding-3-small"
        )
        return response.data[0].embedding

    def add_content(
        self,
        content_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add educational content to the retriever.

        Args:
            content_id: Unique identifier for the content
            text: The content text
            metadata: Optional metadata (topic, difficulty, type, etc.)
        """
        embedding = self._get_embedding(text)

        self.collection.add(
            ids=[content_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata or {}]
        )

    def add_contents_batch(
        self,
        contents: List[Dict[str, Any]]
    ) -> None:
        """
        Add multiple contents at once.

        Args:
            contents: List of dicts with 'id', 'text', and optional 'metadata'
        """
        ids = [c["id"] for c in contents]
        texts = [c["text"] for c in contents]
        metadatas = [c.get("metadata", {}) for c in contents]

        # Get embeddings in batch
        embeddings = []
        for text in texts:
            embeddings.append(self._get_embedding(text))

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant content for a query.

        Args:
            query: Search query
            top_k: Number of results to return
            filter_metadata: Optional filter on metadata fields

        Returns:
            List of relevant documents with scores
        """
        query_embedding = self._get_embedding(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata
        )

        # Format results
        documents = []
        for i in range(len(results["ids"][0])):
            documents.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else None
            })

        return documents

    def get_count(self) -> int:
        """Get number of documents in collection."""
        return self.collection.count()

    def clear(self) -> None:
        """Clear all documents from collection."""
        self.client.delete_collection("educational_content")
        self.collection = self.client.get_or_create_collection(
            name="educational_content",
            metadata={"description": "Educational resources for e-learning"}
        )


def load_course_content(courses_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Load educational content from courses.json file.

    Args:
        courses_path: Path to courses.json. If None, uses default location.

    Returns:
        List of content items for RAG indexing
    """
    import json

    if courses_path is None:
        courses_path = Path(__file__).parent.parent.parent / "data" / "courses.json"
    else:
        courses_path = Path(courses_path)

    if not courses_path.exists():
        print(f"Warning: Courses file not found at {courses_path}")
        return []

    with open(courses_path, 'r') as f:
        data = json.load(f)

    contents = []
    for course in data.get("courses", []):
        if "content" in course:
            # Build topic string from topics list
            topics = course.get("topics", [])
            topic_str = topics[0] if topics else "general"

            contents.append({
                "id": course["course_id"],
                "text": course["content"],
                "metadata": {
                    "topic": topic_str,
                    "topics": ",".join(topics),
                    "difficulty": course.get("difficulty", "intermediate"),
                    "type": course.get("content_type", "article"),
                    "title": course.get("title", ""),
                    "course_id": course["course_id"]
                }
            })

    return contents


def init_sample_content(retriever: SimpleRetriever) -> None:
    """Initialize retriever with educational content from courses.json."""
    if retriever.get_count() == 0:
        print("Loading educational content from courses.json...")
        contents = load_course_content()
        if contents:
            retriever.add_contents_batch(contents)
            print(f"Added {len(contents)} course content documents")
        else:
            print("Warning: No content found in courses.json")
