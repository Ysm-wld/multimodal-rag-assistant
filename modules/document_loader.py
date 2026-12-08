# document_loader.py

import os
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, ArxivLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# document_loader.py

import os
import PyPDF2
from langchain_core.documents import Document
from langchain_community.document_loaders import CSVLoader, ArxivLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_uploaded_file(uploaded_file, file_type):
    """
    Extracts documents from uploaded files (PDF, CSV).
    
    Returns:
        tuple: (docs, error_message) - docs is list of Documents, error_message is None on success
    """
    temp_path = f"temp_{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    docs = []
    error_msg = None

    try:
        if file_type == "pdf":
            reader = PyPDF2.PdfReader(temp_path)
            full_text = ""

            for page in reader.pages:
                full_text += page.extract_text() or ""

            if full_text.strip():
                docs = [
                    Document(
                        page_content=full_text,
                        metadata={"source": uploaded_file.name}
                    )
                ]
            else:
                error_msg = "PDF file appears to be empty or text couldn't be extracted"

        elif file_type == "csv":
            loader = CSVLoader(file_path=temp_path)
            docs = loader.load()
            if not docs:
                error_msg = "CSV file is empty or couldn't be parsed"

    except Exception as e:
        error_msg = f"Error loading {file_type}: {str(e)}"
        docs = []

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return docs, error_msg



def fetch_arxiv_paper(arxiv_id):
    """
    Fetches papers from arXiv using the ID.
    
    Args:
        arxiv_id: arXiv paper ID (e.g., "2301.00001")
        
    Returns:
        List of LangChain Document objects
    """
    try:
        # Clean the arxiv_id (remove any URL parts if present)
        arxiv_id = arxiv_id.strip()
        if "/" in arxiv_id:
            arxiv_id = arxiv_id.split("/")[-1]
        
        loader = ArxivLoader(query=arxiv_id, load_max_docs=1)
        docs = loader.load()
        
        # Verify we actually got something valid
        valid_docs = []
        for doc in docs:
            if doc.page_content and len(doc.page_content.strip()) > 50: # Basic validation
                valid_docs.append(doc)
        
        if not valid_docs:
             # Fallback attempt or just error out
             print(f"Warning: ArxivLoader returned empty content for {arxiv_id}")
             return []
             
        return valid_docs
    except Exception as e:
        print(f"Error fetching arXiv ID {arxiv_id}: {e}")
        return []


def split_documents(docs, chunk_size=1000, chunk_overlap=200):
    """
    Splits documents into smaller chunks for better retrieval.
    
    Args:
        docs: List of LangChain Document objects
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of split Document objects
    """
    if not docs:
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    splits = text_splitter.split_documents(docs)
    return splits