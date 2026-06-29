from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from src.database.qdrant_client import qdrant_manager
from src.retrieval.reranker import reranker
from langchain_classic.retrievers import ContextualCompressionRetriever

# 1. Live Web Search Tool
web_search = DuckDuckGoSearchRun()

@tool
def search_web(query: str) -> str:
    """Search the live web for recent information, news, or general knowledge not found in the internal knowledge base."""
    return web_search.run(query)

# 2. Internal Knowledge Base Tool
@tool
def search_knowledge_base(query: str) -> str:
    """Search the internal Apmosys knowledge base for company documents, training material, policies, and internal context."""
    base_retriever = qdrant_manager.get_vector_store().as_retriever(search_kwargs={"k": 10})
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker, 
        base_retriever=base_retriever
    )
    # Using invoke since it's the modern method
    docs = compression_retriever.invoke(query)
    if not docs:
        return "No relevant internal documents found."
    return "\n\n".join(doc.page_content for doc in docs)

agent_tools = [search_knowledge_base, search_web]
