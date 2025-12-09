from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings # For a free, local embedding model
from langchain_community.vectorstores import Chroma
from pathlib import Path

#Install dependencies: python3 -m pip install sentence-transformers chromadb
# --- Configuration ---
# Use the best free, local model for embeddings
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
# The directory where Chroma will save the vector database on disk
PERSIST_DIRECTORY = "chroma_db_cve_data" 
# The specific CVE file
CVE_FILE_NAME = "chroma_db_cve_data/CVE-2025-32414.md" 
# 

def index_new_cve(file_path: str):
    # 1. Load the document and assign metadata
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()
    
    # Add explicit metadata for isolation/filtering
    for doc in documents:
        doc.metadata["source"] = Path(file_path).name
        doc.metadata["cve_id"] = Path(file_path).stem

    # 2. Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {Path(file_path).name} into {len(chunks)} chunks.")

    # 3. Create embeddings and store in Chroma
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    # Append the new chunks to the existing database (if it exists) or create a new one
    db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=PERSIST_DIRECTORY
    )
    db.persist()
    print(f"Successfully indexed data for {CVE_FILE_NAME}.")

if __name__ == "__main__":
    # 🚨 STEP: Ensure you have your CVE-2025-32414.md file ready in your project directory
    index_new_cve(CVE_FILE_NAME)