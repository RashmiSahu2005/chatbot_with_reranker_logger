import logging
import sys

def setup_logger():
    logger = logging.getLogger("RAG_Chatbot")
    logger.setLevel(logging.INFO)
    
    # Define the format with timestamp
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    # Write logs to a file
    file_handler = logging.FileHandler("app.log")
    file_handler.setFormatter(formatter)
    
    # Output logs to the terminal
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        
    return logger

logger = setup_logger()