from langchain_huggingface import HuggingFaceEmbeddings
from src.core.config import EMBEDDING_MODEL

# We initialize a singleton for embeddings so it can be reused across indexing and retrieval.
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

embeddings = get_embeddings()
