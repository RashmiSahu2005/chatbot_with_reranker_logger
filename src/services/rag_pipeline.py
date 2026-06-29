import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain.tools import tool
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

from src.utils.logger import logger
from src.utils.exceptions import DocumentProcessingError
from src.core.config import LLM_MODEL
from src.database.qdrant_client import qdrant_manager
from src.core.memory import memory_manager
from src.retrieval.reranker import reranker

# Phase 5: LLM Caching - avoids redundant API calls for identical queries
set_llm_cache(InMemoryCache())

class RAGService:
    def __init__(self):
        self.llm = ChatGroq(model_name=LLM_MODEL)
        self.vector_store = qdrant_manager.get_vector_store()
        self.bm25_retriever = None
        self._use_reranker = True  # Default: reranking ON
        
        # 1. Live Web Search Tool — using ddgs directly
        @tool
        def search_web(query: str) -> str:
            """Search the live web using DuckDuckGo for recent news or general knowledge. Use this when the user asks about current events or topics NOT available in the internal knowledge base. Do NOT use this for specific URLs — use scrape_url instead."""
            try:
                from ddgs import DDGS
                with DDGS() as ddgs:
                    results = list(ddgs.text(query, max_results=5))
                if not results:
                    return "No web results found."
                return "\n\n".join(
                    f"**{r.get('title', '')}**\n{r.get('body', '')}" for r in results
                )
            except Exception as e:
                return f"Web search failed: {str(e)}"

        # 2. URL Scraper Tool — reads actual page content from a given URL
        @tool
        def scrape_url(url: str) -> str:
            """Fetch and read the full text content of a specific URL or webpage. Use this whenever the user provides a URL and asks about its content, asks you to summarize it, or asks what a page contains."""
            try:
                import requests as req
                from bs4 import BeautifulSoup
                headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}
                response = req.get(url, headers=headers, timeout=10)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, "lxml")
                # Remove scripts, styles, nav, footer for cleaner text
                for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    tag.decompose()
                text = soup.get_text(separator="\n", strip=True)
                # Trim to first 4000 chars to avoid token overflow
                return text[:4000] if len(text) > 4000 else text
            except Exception as e:
                return f"Failed to scrape URL '{url}': {str(e)}"

        # 3. Internal Knowledge Base Tool (Phase 5: Hybrid Search)
        @tool
        def search_knowledge_base(query: str) -> str:
            """Search the internal Apmosys knowledge base for company documents, training material, onboarding policies, and internal context. Always try this first before searching the web."""
            base_retriever = self.vector_store.as_retriever(search_kwargs={"k": 10})
            
            # Phase 5: Hybrid Search - combine BM25 keywords + Qdrant vectors
            if self.bm25_retriever:
                base_retriever = EnsembleRetriever(
                    retrievers=[self.bm25_retriever, base_retriever],
                    weights=[0.4, 0.6]
                )
            
            # Reranker Toggle: apply cross-encoder only if enabled
            if self._use_reranker:
                compression_retriever = ContextualCompressionRetriever(
                    base_compressor=reranker, 
                    base_retriever=base_retriever
                )
                docs = compression_retriever.invoke(query)
            else:
                docs = base_retriever.invoke(query)
            
            if not docs:
                return "No relevant internal documents found."
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.agent_tools = [search_knowledge_base, search_web, scrape_url]
        
        system_prompt = (
            "You are an intelligent Apmosys Onboarding Assistant with access to three tools:\n"
            "1. search_knowledge_base: Always call this FIRST for questions about Apmosys, onboarding, company policies, and internal documents.\n"
            "2. scrape_url: Call this IMMEDIATELY when the user provides a URL and asks about its content, to summarize it, or to analyze it. Do not use search_web for URL-specific questions.\n"
            "3. search_web: Use this for general knowledge, current events, or when knowledge_base returns no results.\n"
            "CRITICAL RULES FOR YOUR FINAL ANSWER:\n"
            "- Always base your answer on the actual tool output. Be detailed and helpful.\n"
            "- NEVER explain your thought process, what tools you used, or why a tool failed.\n"
            "- NEVER say 'Based on the available tools...'.\n"
            "- Provide ONLY the direct, conversational answer to the user's question."
        )
        
        # Phase 4: LangGraph ReAct Agent
        self.agent = create_react_agent(self.llm, tools=self.agent_tools, prompt=system_prompt)

    def process_file(self, file_path: str, filename: str):
        logger.info(f"Started processing file: {filename}")
        try:
            text_content = ""
            
            if filename.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
                pages = loader.load()
                text_content = "\n".join([p.page_content for p in pages])
            elif filename.endswith('.csv'):
                df = pd.read_csv(file_path)
                text_content = df.to_string()
            elif filename.endswith('.xlsx'):
                df = pd.read_excel(file_path)
                text_content = df.to_string()
            else:
                raise DocumentProcessingError(f"Unsupported file type: {filename}")

            logger.info("Chunking document text...")
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = text_splitter.split_text(text_content)
            
            logger.info("Creating vector embeddings and storing in Qdrant...")
            metadatas = [{"source": filename, "file_type": filename.split('.')[-1]} for _ in chunks]
            self.vector_store.add_texts(texts=chunks, metadatas=metadatas)
            
            # Phase 5: Initialize BM25 Keyword Retriever for Hybrid Search
            logger.info("Initializing BM25 retriever for Hybrid Search...")
            self.bm25_retriever = BM25Retriever.from_texts(chunks, metadatas=metadatas)
            self.bm25_retriever.k = 5
            
            logger.info("Vector store and Keyword cache updated successfully.")
            
        except Exception as e:
            logger.error(f"Failed during document processing: {str(e)}")
            raise DocumentProcessingError(f"Error processing {filename}: {str(e)}")

    def query(self, question: str, session_id: str = "default_session", use_reranker: bool = True) -> str:
        self._use_reranker = use_reranker
        logger.info(f"Reranker is {'ENABLED' if use_reranker else 'DISABLED'}")
        logger.info(f"Received query: {question} for session: {session_id}")
        memory = memory_manager.get_memory(session_id)
        
        try:
            chat_history = memory.load_memory_variables({})["history"]
            input_message = f"Previous Conversation Context:\n{chat_history}\n\nCurrent Question: {question}"
            
            response = self.agent.invoke({"messages": [("user", input_message)]})
            raw_content = response["messages"][-1].content
            
            # LangGraph may return content as a list of blocks or a plain string
            if isinstance(raw_content, list):
                answer = " ".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in raw_content
                ).strip()
            else:
                answer = str(raw_content)
            
            memory.save_context({"input": question}, {"output": answer})
            
            logger.info("Agent answered successfully.")
            return answer
        except Exception as e:
            logger.error(f"Error during agent execution: {e}")
            return f"I encountered an error while trying to answer that: {str(e)}"

    def _retrieve_chunks(self, question: str, with_reranker: bool) -> list[dict]:
        """Directly retrieve document chunks with or without reranking. Returns list of chunk dicts."""
        base_retriever = self.vector_store.as_retriever(search_kwargs={"k": 10})

        if self.bm25_retriever:
            base_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, base_retriever],
                weights=[0.4, 0.6]
            )

        if with_reranker:
            compression_retriever = ContextualCompressionRetriever(
                base_compressor=reranker,
                base_retriever=base_retriever
            )
            docs = compression_retriever.invoke(question)
        else:
            docs = base_retriever.invoke(question)

        return [
            {
                "rank": i + 1,
                "content": doc.page_content[:300],  # First 300 chars as preview
                "source": doc.metadata.get("source", "unknown"),
            }
            for i, doc in enumerate(docs[:5])  # Top 5 only
        ]

    def compare(self, question: str) -> dict:
        """Compare retrieval pipeline with reranker ON vs OFF. Returns top chunks from each."""
        logger.info(f"Running comparison retrieval for: {question}")
        reranked_chunks = self._retrieve_chunks(question, with_reranker=True)
        raw_chunks = self._retrieve_chunks(question, with_reranker=False)

        # Also generate LLM answer from each set of chunks (bypassing cache via unique prefix)
        def chunks_to_context(chunks):
            return "\n\n".join(f"[Chunk {c['rank']}] {c['content']}" for c in chunks)

        def synthesize(context, question):
            from langchain_core.messages import HumanMessage, SystemMessage
            msgs = [
                SystemMessage(content="You are a helpful assistant. Answer based only on the context provided."),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}")
            ]
            return self.llm.invoke(msgs).content

        reranked_context = chunks_to_context(reranked_chunks)
        raw_context = chunks_to_context(raw_chunks)

        reranked_answer = synthesize(reranked_context, question) if reranked_chunks else "No documents found."
        raw_answer = synthesize(raw_context, question) if raw_chunks else "No documents found."

        return {
            "reranked_chunks": reranked_chunks,
            "raw_chunks": raw_chunks,
            "reranked_answer": reranked_answer,
            "raw_answer": raw_answer,
        }

rag_service = RAGService()