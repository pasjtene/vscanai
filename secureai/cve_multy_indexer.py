from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from pathlib import Path
import os

# --- Configuration ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
PERSIST_DIRECTORY = "chroma_db_cve_data" 
# New: Directory containing all your CVE Markdown files
SOURCE_DATA_DIR = "cve_data_source" 
# ---------------------

def index_all_cve_files():
    # 1. Load ALL documents from the source directory
    print(f"Loading all .md files from: {SOURCE_DATA_DIR}")
    
    # We use DirectoryLoader to automatically find and load multiple files.
    # glob="**/*.md" tells it to find all .md files recursively.
    # loader_cls=TextLoader ensures it's read as plain text, which avoids 
    # the complexity of UnstructuredLoader but requires structured Markdown.
    loader = DirectoryLoader(
        path=SOURCE_DATA_DIR,
        glob="**/*.md",
        loader_cls=TextLoader,
        show_progress=True,
        # Pass encoding to the TextLoader used by DirectoryLoader
        loader_kwargs={'encoding': 'utf-8'}
    )
    
    # Load documents from all files
    documents = loader.load()
    
    if not documents:
        print("No documents found. Check your SOURCE_DATA_DIR and file extensions.")
        return

    # 2. Add custom metadata (CVE ID) and clean up
    for doc in documents:
        # doc.metadata["source"] is already set by DirectoryLoader
        # Extract CVE ID from the file name (e.g., 'CVE-2025-32414.md' -> 'CVE-2025-32414')
        file_name = doc.metadata.get("source", "")
        doc.metadata["cve_id"] = Path(file_name).stem
    
    print(f"Total documents loaded: {len(documents)}")
    
    # 3. Split the documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    
    # 4. Create embeddings and store in Chroma
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    # Check if the database already exists and delete it to ensure a clean re-indexing
    # NOTE: In a production environment, you would use db.add_documents() or update_documents()
    # to avoid deleting and re-indexing everything. For simplicity here, we re-index.
    if os.path.exists(PERSIST_DIRECTORY):
        print(f"Deleting existing database directory: {PERSIST_DIRECTORY}")
        import shutil
        shutil.rmtree(PERSIST_DIRECTORY)

    print("Creating new Chroma Vector Database...")
    db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=PERSIST_DIRECTORY
    )
    db.persist()
    print("✅ Indexing complete. ChromaDB created and persisted successfully.")

if __name__ == "__main__":
    index_all_cve_files()