from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from src.core.config import QDRANT_PATH, COLLECTION_NAME
from src.retrieval.embeddings import embeddings
from src.utils.logger import logger

class QdrantManager:
    def __init__(self):
        self.client = QdrantClient(path=QDRANT_PATH)
        self.collection_name = COLLECTION_NAME
        
        # Check if collection exists. If not, create it dynamically
        if not self.client.collection_exists(self.collection_name):
            self._create_collection()
            
        try:
            self.vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection_name,
                embedding=embeddings,
            )
        except Exception as e:
            logger.warning(f"Dimension mismatch or error: {e}. Recreating collection...")
            self.client.delete_collection(self.collection_name)
            self._create_collection()
            self.vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection_name,
                embedding=embeddings,
            )

    def _create_collection(self):
        logger.info(f"Dynamically detecting embedding dimension...")
        dummy_vector = embeddings.embed_query("test")
        dim = len(dummy_vector)
        logger.info(f"Detected dimension: {dim}. Creating collection '{self.collection_name}'...")
        
        from qdrant_client.http.models import Distance, VectorParams
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    def get_vector_store(self) -> QdrantVectorStore:
        return self.vector_store

qdrant_manager = QdrantManager()
