from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

def get_reranker() -> FlashrankRerank:
    # Flashrank allows lightning fast, local cross-encoder reranking
    return FlashrankRerank()

reranker = get_reranker()
