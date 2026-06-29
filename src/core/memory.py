from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_groq import ChatGroq
from src.core.config import LLM_MODEL

class MemoryManager:
    def __init__(self):
        self.sessions = {}
        # We use the LLM to summarize older messages when the token limit is exceeded
        self.llm = ChatGroq(model_name=LLM_MODEL)
    
    def get_memory(self, session_id: str) -> ConversationSummaryBufferMemory:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationSummaryBufferMemory(
                llm=self.llm,
                max_token_limit=1000, # Summarize conversations exceeding 1000 tokens
                return_messages=False # We want a string for easy injection into the prompt
            )
        return self.sessions[session_id]

memory_manager = MemoryManager()
