import streamlit as st
import os
import re
from typing import Dict, Any

# Disable GPU for embeddings to avoid meta tensor issues
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Imports for LLM
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
# Imports for RAG (ChromaDB)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- RAG CONFIGURATION ---
PERSIST_DIRECTORY = "chroma_db_cve_data" 
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# -----------------------------------------------------------

def extract_cve_reference(text):
    """Extract CVE IDs from text using regex."""
    cve_pattern = r'CVE-\d{4}-\d{4,7}'
    return re.findall(cve_pattern, text.upper())

def load_rag_chain():
    # 1. Initialize the LLM (Ollama/Gemma)
    llm = Ollama(
        model="gemma3:4b", 
        base_url="http://localhost:11434",
        temperature=0.1
    )
    
    # 2. Load the Embedding Model with CPU device
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # 3. Load the Chroma Vector Database from disk
    try:
        vectorstore = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embeddings
        )
        # Test if we have data
        count = vectorstore._collection.count()
        st.sidebar.info(f"📚 Knowledge base: {count} CVE documents loaded")
    except Exception as e:
        st.error(f"❌ Error loading Vector Store: {e}")
        st.info("Please run the indexing script first to create the vector database.")
        return None
    
    # 4. Create the Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})  # Get top 5 relevant docs
    
    # 5. Define the RAG Prompt Template
    RAG_PROMPT_TEMPLATE = """
    You are a helpful and knowledgeable AI assistant. Answer the user question truthfully.
    For Vulnerability Assessment queries, Analyze the user's system 
    configuration against known vulnerabilities and provide detailed assessment.
    
    --- CONTEXT (Relevant CVE Vulnerability Data) ---
    {context}
    
    --- USER'S SYSTEM CONFIGURATION ---
    {system_context}
    
    --- USER'S QUESTION ---
    {question}
    
    --- ANALYSIS TASK ---
    1. Identify if the question mentions specific CVE(s). If yes, focus on those CVEs.
    2. If no specific CVE is mentioned but the question is about a product/version, 
       check if any vulnerabilities in the CONTEXT affect that product/version.
    3. If the CONTEXT contains relevant vulnerability information:
       - State clearly if the system is VULNERABLE or NOT VULNERABLE
       - List affected versions from the CONTEXT
       - List fixed/patched versions
       - Provide specific mitigation steps
       - Rate the severity (Critical/High/Medium/Low)
    4. If the CONTEXT does not contain relevant information:
       - State "No matching vulnerability data found in knowledge base"
       - Suggest checking official sources
       - If appropriate, provide general security best practices
    
    Be precise and reference specific information from the CONTEXT.
    Always base your assessment ONLY on the provided CONTEXT.
    
    --- ASSESSMENT REPORT ---
    """
    
    RAG_PROMPT = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE, 
        input_variables=["context", "system_context", "question"]
    )
    
    # 6. Create a custom chain
    def format_docs(docs):
        """Format retrieved documents with source information."""
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            cve_id = doc.metadata.get("cve_id", "Unknown")
            formatted.append(f"[Document {i}: {cve_id} - {source}]\n{doc.page_content}\n")
        return "\n---\n".join(formatted)
    
    def extract_question(input_dict):
        return input_dict.get("question", "")
    
    def extract_system_context(input_dict):
        return input_dict.get("system_context", "")
    
    # Create the retrieval chain
    rag_chain = (
        {
            "context": RunnableLambda(extract_question) | retriever | format_docs,
            "system_context": RunnableLambda(extract_system_context),
            "question": RunnableLambda(extract_question),
        }
        | RAG_PROMPT
        | llm
    )
    
    return rag_chain, retriever, vectorstore

# --- STREAMLIT INTERFACE ---
st.set_page_config(
    page_title="CVE Vulnerability Assessment System",
    page_icon="🛡️",
    layout="wide"
)

# Initialize session state
if 'system_context' not in st.session_state:
    st.session_state.system_context = """OS: Windows 11 Pro 23H2
Third-party software: 
- F5 BIG-IP 16.1.1
- Apache HTTP Server 2.4.55
- Python 3.9.0
- Microsoft Edge 120.0.2210.91"""

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Sidebar
with st.sidebar:
    st.title("🛡️ CVE Assessment System")
    st.markdown("---")
    
    st.subheader("System Configuration")
    st.session_state.system_context = st.text_area(
        "Enter system inventory:",
        st.session_state.system_context,
        height=250,
        help="List OS, software versions, and configurations"
    )
    
    st.markdown("---")
    st.subheader("Quick CVE Checks")
    
    # Quick check buttons for common queries
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Check F5 BIG-IP"):
            st.session_state.quick_query = "Is my F5 BIG-IP 16.1.1 vulnerable?"
    with col2:
        if st.button("Check Windows 11"):
            st.session_state.quick_query = "Is Windows 11 23H2 vulnerable?"
    
    if st.button("Check All Software"):
        st.session_state.quick_query = "Check all software in my system for vulnerabilities"
    
    st.markdown("---")
    st.subheader("Knowledge Base Info")
    if os.path.exists(PERSIST_DIRECTORY):
        st.success("✓ Vector database loaded")
    else:
        st.error("✗ No vector database found")
        st.info("Run indexing script first")

# Main interface
st.title("🛡️ CVE Vulnerability Assessment System")
st.markdown("Assess your system against known vulnerabilities using local RAG with Gemma 3")

# Quick query from sidebar
if 'quick_query' in st.session_state and st.session_state.quick_query:
    user_question = st.session_state.quick_query
    del st.session_state.quick_query
else:
    user_question = ""

# Main question input
user_question = st.text_input(
    "**Enter your vulnerability query:**",
    value=user_question,
    placeholder="Examples: 'Is F5 BIG-IP 16.1 vulnerable?', 'Check CVE-2022-27381', 'Windows 11 security issues'",
    key="main_input"
)

# Example queries
with st.expander("📋 Example Queries"):
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("CVE-2022-27381"):
            st.session_state.main_input = "Tell me about CVE-2022-27381 and if my F5 BIG-IP is vulnerable"
    with col2:
        if st.button("CVE-2025-58474"):
            st.session_state.main_input = "Is Windows 11 vulnerable to CVE-2025-58474?"
    with col3:
        if st.button("Apache Vulnerabilities"):
            st.session_state.main_input = "What vulnerabilities affect Apache HTTP Server 2.4.55?"

# Process query
if user_question:
    # Extract CVE references from question
    cves_in_question = extract_cve_reference(user_question)
    
    # Display analysis info
    with st.expander("🔍 Analysis Details", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Detected in query:**")
            if cves_in_question:
                for cve in cves_in_question:
                    st.code(cve)
            else:
                st.write("No specific CVE mentioned")
        with col2:
            st.write("**System being analyzed:**")
            st.text(st.session_state.system_context[:200] + "...")
    
    if st.button("🚀 Start Vulnerability Assessment", type="primary"):
        with st.spinner("🔄 Loading RAG system..."):
            result = load_rag_chain()
            
            if result is None:
                st.stop()
            
            llm_chain, retriever, vectorstore = result
            
            with st.spinner("🔎 Searching vulnerability database..."):
                # Get relevant documents for display
                relevant_docs = retriever.get_relevant_documents(user_question)
                
                # Display retrieved documents
                with st.expander(f"📄 Retrieved Documents ({len(relevant_docs)} found)"):
                    for i, doc in enumerate(relevant_docs, 1):
                        source = doc.metadata.get("source", "Unknown")
                        cve_id = doc.metadata.get("cve_id", "Unknown")
                        with st.container():
                            st.markdown(f"**Document {i}: {cve_id}**")
                            st.caption(f"Source: {source}")
                            st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)
                            st.divider()
                
                with st.spinner("🤖 Analyzing with AI..."):
                    try:
                        response = llm_chain.invoke({
                            "system_context": st.session_state.system_context,
                            "question": user_question
                        })
                        
                        # Display results
                        st.success("✅ Assessment Complete")
                        
                        # Results container
                        with st.container():
                            st.markdown("---")
                            st.markdown("## 📋 Vulnerability Assessment Report")
                            st.markdown(response)
                            
                            # Add to chat history
                            st.session_state.chat_history.append({
                                "question": user_question,
                                "response": response,
                                "cves_detected": cves_in_question
                            })
                        
                    except Exception as e:
                        st.error(f"❌ Error during analysis: {e}")

# Chat history
if st.session_state.chat_history:
    st.markdown("---")
    st.subheader("📜 Assessment History")
    
    for i, chat in enumerate(reversed(st.session_state.chat_history[-5:]), 1):
        with st.expander(f"Query {len(st.session_state.chat_history)-i+1}: {chat['question'][:50]}..."):
            st.markdown("**Question:**")
            st.write(chat["question"])
            
            if chat["cves_detected"]:
                st.markdown("**CVEs Detected:**")
                for cve in chat["cves_detected"]:
                    st.code(cve)
            
            st.markdown("**Assessment:**")
            st.write(chat["response"])
    
    if st.button("Clear History"):
        st.session_state.chat_history = []
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🛡️ <b>Local RAG Vulnerability Assessment System</b></p>
    <p>Uses: Ollama (Gemma 3 4B) + ChromaDB + LangChain</p>
</div>
""", unsafe_allow_html=True)