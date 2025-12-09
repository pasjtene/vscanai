#!/usr/bin/env python3
"""
Index multiple CVE markdown files into ChromaDB for RAG.
Place all your CVE .md files in a folder and run this script.
"""
import os
import glob
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Configuration
CVE_DATA_DIR = "./cve_data_ds"  # Folder containing CVE markdown files
PERSIST_DIRECTORY = "chroma_db_cve_data_ds"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def index_cve_files():
    """
    Load and index all CVE markdown files from the specified directory.
    """
    # Get all markdown files
    cve_files = glob.glob(os.path.join(CVE_DATA_DIR, "*.md"))
    
    if not cve_files:
        print(f"No .md files found in {CVE_DATA_DIR}")
        print("Please add CVE markdown files to this directory.")
        return
    
    print(f"Found {len(cve_files)} CVE files to index:")
    for file in cve_files:
        print(f"  - {os.path.basename(file)}")
    
    # Load the embedding model
    print("\nLoading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Load and process all documents
    all_documents = []
    
    for cve_file in cve_files:
        try:
            loader = TextLoader(cve_file, encoding='utf-8')
            documents = loader.load()
            
            # Add metadata to each document
            for doc in documents:
                doc.metadata["source"] = os.path.basename(cve_file)
                doc.metadata["cve_id"] = os.path.basename(cve_file).replace(".md", "")
            
            all_documents.extend(documents)
            print(f"✓ Loaded {os.path.basename(cve_file)}")
            
        except Exception as e:
            print(f"✗ Error loading {cve_file}: {e}")
    
    if not all_documents:
        print("No documents loaded. Exiting.")
        return
    
    # Split documents into chunks
    print("\nSplitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    
    chunks = text_splitter.split_documents(all_documents)
    print(f"Created {len(chunks)} chunks from {len(all_documents)} documents.")
    
    # Create and persist the vector store
    print("\nCreating vector store...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    
    print(f"\n✅ Indexing complete!")
    print(f"✅ Vector store saved to: {PERSIST_DIRECTORY}")
    print(f"✅ Total documents indexed: {len(chunks)}")
    
    # Display sample statistics
    collection = vectorstore._collection
    print(f"✅ Total vectors in ChromaDB: {collection.count()}")

if __name__ == "__main__":
    # Create CVE data directory if it doesn't exist
    os.makedirs(CVE_DATA_DIR, exist_ok=True)
    
    # Check if we have existing data
    if os.path.exists(PERSIST_DIRECTORY):
        response = input(f"Vector store '{PERSIST_DIRECTORY}' already exists. Overwrite? (y/n): ")
        if response.lower() != 'y':
            print("Exiting without changes.")
            exit()
    
    index_cve_files()