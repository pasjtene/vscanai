import streamlit as st
import os

# Disable GPU for embeddings to avoid meta tensor issues
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Imports for LLM
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
# Imports for RAG (ChromaDB)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- RAG CONFIGURATION (Must match the indexing script) ---
PERSIST_DIRECTORY = "chroma_db_cve_data" 
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# -----------------------------------------------------------

class CustomRetrievalQA:
    def __init__(self, llm, retriever, system_context):
        self.llm = llm
        self.retriever = retriever
        self.system_context = system_context
        
        # Define the prompt template
        self.prompt_template = PromptTemplate(
            template="""
            You are a helpful and knowledgeable AI assistant.
            Answer the user question truthfully.

            **INSTRUCTIONS:**
            1. Use the provided **CONTEXT (CVE Vulnerability Data)** to answer questions about specific CVEs or system vulnerabilities.
            2. If the context is empty or does not contain a relevant answer, **use your general knowledge** to answer the user's question.
            3. Always consider the **USER SYSTEM CONFIGURATION** for vulnerability assessments.
            4. Always provide References if they are available
            5. When analysing vulnerabilities, always provide **Mitigation and Fixes** when available 
            
            --- CONTEXT (CVE Vulnerability Data) ---
            {context}
            
            --- USER SYSTEM CONFIGURATION ---
            {system_context}
            
            --- USER QUESTION ---
            {question}
            
            --- VULNERABILITY ASSESSMENT ---
            Answer the user question
            
            Answer:
            """,
            input_variables=["context", "system_context", "question"]
        )
    
    def invoke(self, question):
        # Retrieve relevant documents
        docs = self.retriever.get_relevant_documents(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Format the prompt
        prompt = self.prompt_template.format(
            context=context,
            system_context=self.system_context,
            question=question
        )
        
        # Get response from LLM
        response = self.llm.invoke(prompt)
        return {"result": response}

def load_rag_chain(system_context):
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
    except Exception as e:
        st.error(f"Error loading Vector Store. Did you run the indexing script? Error: {e}")
        return None
    
    # 4. Create the Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 5. Create custom chain
    rag_chain = CustomRetrievalQA(llm, retriever, system_context)
    
    return rag_chain

# --- STREAMLIT INTERFACE ---
if 'system_context' not in st.session_state:
    st.session_state.system_context = "OS: CentOS Linux 7.9.2009. Third-party software: Nginx 1.20.1, Python 3.6.8."

st.title("🛡️ CVE Vulnerability Checker (RAG - Gemma Local)")
st.markdown("Ask a question about a CVE, and the system uses indexed data to answer.")

# System context input
st.sidebar.subheader("System Data (Configuration)")
st.session_state.system_context = st.sidebar.text_area(
    "Paste your system inventory here:",
    st.session_state.system_context,
    height=200
)

# User question input
user_question = st.text_input(
    "Enter your CVE or System Question:",
    placeholder="e.g., Is my CentOS 7 system vulnerable to CVE-2025-32414?"
)

if st.button("Check Vulnerability"):
    if not user_question:
        st.warning("Please enter a question.")
    else:
        with st.spinner("Loading RAG chain..."):
            llm_chain = load_rag_chain(st.session_state.system_context)
            
        if llm_chain is None:
            st.error("Failed to load RAG chain. Please check if the vector database exists.")
            st.stop()
            
        with st.spinner("Analyzing CVE and System Data using RAG..."):
            try:
                response = llm_chain.invoke(user_question)
                
                st.success("Analysis Complete")
                st.markdown("### Assessment Result")
                st.write(response.get("result", "Could not generate an answer."))
                
            except Exception as e:
                st.error(f"Error during analysis: {e}")