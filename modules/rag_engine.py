# rag_engine.py

from langchain_community.vectorstores import FAISS


def create_vector_store(document_splits, embeddings):
    """
    Creates a FAISS vector store from document splits.
    """
    if not document_splits:
        return None

    vector_store = FAISS.from_documents(
        documents=document_splits,
        embedding=embeddings
    )
    return vector_store


def add_to_vector_store(existing_store, new_splits, embeddings):
    """
    Adds new documents to an existing vector store.
    """
    if not new_splits:
        return existing_store

    if existing_store is None:
        return create_vector_store(new_splits, embeddings)

    # Create a new store from new splits and merge
    new_store = FAISS.from_documents(documents=new_splits, embedding=embeddings)
    existing_store.merge_from(new_store)
    return existing_store


def retrieve_relevant_context(vector_store, query, k=4):
    """
    Retrieves relevant document chunks for a query.
    
    Returns:
        Tuple of (context_string, source_documents)
    """
    if vector_store is None:
        return "", []

    try:
        docs = vector_store.similarity_search(query, k=k)
        
        if not docs:
            return "", []

        # Combine retrieved chunks into context
        context_parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get('source', 'Unknown')
            context_parts.append(f"[Source {i}: {source}]\n{doc.page_content}")

        context = "\n\n---\n\n".join(context_parts)
        return context, docs

    except Exception as e:
        print(f"Error retrieving context: {e}")
        return "", []