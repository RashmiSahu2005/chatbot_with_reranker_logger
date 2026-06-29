import os
from dotenv import load_dotenv

load_dotenv()

# Qdrant Database Settings
# Using local disk storage for development. This could be switched to a cloud URL.
QDRANT_PATH = os.getenv("QDRANT_PATH", "local_qdrant/")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "apmosys_knowledge")

# Model Settings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Groq models
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
