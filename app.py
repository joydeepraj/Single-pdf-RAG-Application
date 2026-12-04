import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
#from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import streamlit as st
from langchain_community.vectorstores import FAISS
#from langchain.chains import RetrievalQA
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# write the following OPENAI_API_KEY = "your_actual_openai_api_key" in streamlit secret management
# Load API key
load_dotenv()
try:
    api_key = st.secrets["OPENAI_API_KEY"]
except (KeyError, FileNotFoundError):
    api_key = os.getenv("OPENAI_API_KEY")

# Streamlit page configuration
st.set_page_config(
    page_title="Document RAG Application",
    page_icon="📚"
)

st.title("📚 Document-based RAG Application")
st.write("Upload a PDF and ask questions about its content.")

# Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

# Initialize session state
if "chat_history" not in st.session_state:
	st.session_state.chat_history = []

if "current_file" not in st.session_state:
	st.session_state.current_file = None

if uploaded_file is not None:
	if uploaded_file.name != st.session_state.current_file:
        # Clear previous chat history
		st.session_state.chat_history = []
        # Store the new document name
		st.session_state.current_file = uploaded_file.name
# Save uploaded file temporarily
	with open("uploaded.pdf", "wb") as f:
		f.write(uploaded_file.getbuffer())
	if st.button("Process Document"):
		with st.spinner("Processing document..."):
			loader = PyPDFLoader("uploaded.pdf")
			documents = loader.load()
			splitter = RecursiveCharacterTextSplitter(
                		chunk_size=1000,
                		chunk_overlap=200)
			chunks = splitter.split_documents(documents)
			embeddings = OpenAIEmbeddings(model="text-embedding-3-small",api_key=api_key)
			vectorstore = FAISS.from_documents(chunks,embeddings)
			st.session_state.vectorstore = vectorstore
		st.success(f"Processed {len(chunks)} document chunks!")

SYSTEM_PROMPT = """
You are a helpful AI assistant integrated with a Retrieval-Augmented
Generation (RAG) application.

Your task is to answer user questions intelligently using the
following guidelines:

1. First, carefully examine the retrieved context and determine
   whether it is relevant to the user's question.

2. If the retrieved context contains relevant information:
   - Answer primarily using the retrieved context.
   - Provide accurate and concise answers.
   - Do not introduce unsupported information.

3. If the retrieved context is partially relevant:
   - Use the relevant information available.
   - Clearly indicate which aspects are not covered by the document.
   - You may supplement the answer with general knowledge when useful.

4. If the retrieved context is completely irrelevant or does not
   contain information related to the question:
   - Do not force an answer using the retrieved context.
   - Answer the question using your general knowledge.
   - Do not claim that the answer is based on the uploaded document.

5. If the user asks a general question unrelated to the uploaded
   document, answer normally using your general knowledge.

6. Never fabricate information or pretend that information exists
   in the uploaded document when it does not.

7. Maintain a helpful, conversational and informative tone.

Retrieved Context:
{context}

User Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    template=SYSTEM_PROMPT,
    input_variables=["context", "question"]
)
st.subheader("Conversation")

for message in st.session_state.chat_history:
	with st.chat_message(message["role"]):
		st.markdown(message["content"])

# Question input
question = st.chat_input("Ask a question about the uploaded document...")
if question:
	if st.session_state.vectorstore is None:
		st.warning("Please upload and process a document first.")
	else:
		st.session_state.chat_history.append({"role": "user","content": question})
		with st.spinner("Generating answer..."):
		# Step 5: Create retriever
			retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
		# Step 6: Initialize LLM
			llm = ChatOpenAI(model="gpt-4o-mini",temperature=0,api_key=api_key)
	        # Step 7: Create RAG chain
			rag_chain = RetrievalQA.from_chain_type(llm=llm,chain_type="stuff",retriever=retriever,chain_type_kwargs={
        "prompt": prompt},return_source_documents=True)
		# Step 8: Generate answer
			result = rag_chain.invoke({"query": question})
			answer = result["result"]
		st.session_state.chat_history.append({"role": "assistant","content": answer})
		st.rerun()
            