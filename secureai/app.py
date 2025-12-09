import streamlit as st
from langchain.llms import OpenAI
# Import tools for RAG (you'd need to set this up fully)
# from langchain.vectorstores import FAISS
# from langchain.chains import RetrievalQA

#Install following dependencies
# python3 -m pip install streamlit langchain faiss-cpu sentence-transformers openai
#python3 -m pip install langchain-community

# --- 1. SET UP THE LLM AND DATA (Simplified for example) ---

OPENAI_API_KEY = "YOUR_OPENAI_API_KEY" #We need to get this from .env

# This would be your function to load/setup the RAG pipeline
def load_rag_chain():
    # Placeholder: In a full RAG app, this would load the Vector Store (FAISS)
    # and create the RetrievalQA chain.
    # For now, we'll just return a basic LLM instance.
    llm = OpenAI(api_key=OPENAI_API_KEY, temperature=0)
    return llm

llm_chain = load_rag_chain()

# --- 2. STREAMLIT WEB INTERFACE ---
st.title("🛡️ CVE Vulnerability Checker (RAG Prototype)")
st.markdown("Ask a question about a CVE and your system configuration.")

# The user's input box
user_question = st.text_input(
    "Enter your CVE or System Question:",
    placeholder="e.g., Is my CentOS 7 system vulnerable to CVE-2024-1234, and why?"
)

# A simplified way to inject the private data for a quick test
st.sidebar.subheader("System Data (Pre-Trained Context)")
system_context = st.sidebar.text_area(
    "Paste your system inventory here:",
    "OS: CentOS Linux 7.9.2009. Third-party software: Nginx 1.20.1, Python 3.6.8.",
    height=200
)

# Button to trigger the check
if st.button("Check Vulnerability"):
    if not user_question:
        st.warning("Please enter a question.")
    else:
        # --- 3. GENERATE THE FINAL RESPONSE ---
        with st.spinner("Analyzing CVE and System Data..."):
            
            # Combine the user's question with the 'private' system context
            full_prompt = f"""
            You are a security expert. Analyze the following system configuration
            data and the user's question to determine the vulnerability status.
            
            --- SYSTEM CONFIGURATION ---
            {system_context}
            
            --- USER QUESTION ---
            {user_question}
            
            --- VULNERABILITY ASSESSMENT ---
            Based on the provided configuration, is the system vulnerable? Explain your reasoning clearly.
            """
            
            # Call the LLM
            response = llm_chain.invoke(full_prompt)
            
            # Display the result
            st.success("Analysis Complete")
            st.write(response)

# --- HOW TO RUN ---
# 1. Save this code as app.py
# 2. Run in your terminal: streamlit run app.py