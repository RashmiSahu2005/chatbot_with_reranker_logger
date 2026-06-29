from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
import shutil
import os

from src.services.rag_pipeline import rag_service
from src.utils.logger import logger
from src.utils.exceptions import DocumentProcessingError

app = FastAPI(title="Modular RAG API")

# Bind our custom exception to FastAPI
@app.exception_handler(DocumentProcessingError)
async def doc_processing_exception_handler(request: Request, exc: DocumentProcessingError):
    logger.error(f"API Error returned to user: {exc.message}")
    return JSONResponse(status_code=400, content={"error": exc.message})

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    logger.info(f"API Triggered: /upload with file {file.filename}")
    
    # Save uploaded file temporarily for processing
    temp_file_path = f"temp_{file.filename}"
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Pass to our service
        rag_service.process_file(temp_file_path, file.filename)
        return {"status": "success", "message": f"{file.filename} processed and embedded."}
        
    finally:
        # Clean up the temp file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.post("/query")
async def query_document(question: str, session_id: str = "default_session", use_reranker: bool = True):
    logger.info(f"API Triggered: /query for session {session_id}, reranker={'ON' if use_reranker else 'OFF'}")
    try:
        answer = rag_service.query(question, session_id, use_reranker=use_reranker)
        return {"status": "success", "answer": answer}
    except DocumentProcessingError as e:
        raise e
    except Exception as e:
        logger.error(f"Unexpected error during query: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during query generation.")

@app.post("/compare")
async def compare_retrieval(question: str):
    """Run retrieval with and without reranker and return chunks + answers for both."""
    logger.info(f"API Triggered: /compare for question: {question}")
    try:
        result = rag_service.compare(question)
        return {"status": "success", **result}
    except Exception as e:
        logger.error(f"Error during compare: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Compare failed: {str(e)}")