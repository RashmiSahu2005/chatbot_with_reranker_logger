class RAGApplicationError(Exception):
    """Base exception for the RAG App"""
    pass

class DocumentProcessingError(RAGApplicationError):
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)