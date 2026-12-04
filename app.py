import hashlib
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
st.set_page_config(page_title="Document RAG Application", page_icon="📚", layout="wide")
st.title("📚 Multi-PDF Document RAG Application")
st.caption("Upload multiple PDFs and ask questions across the complete collection.")

SYSTEM_PROMPT = """
You are a helpful assistant in a Retrieval-Augmented Generation application.
First determine whether the retrieved context is relevant to the question.
If relevant, answer primarily from the context and do not add unsupported
document-specific claims. If partially relevant, use relevant information,
identify what the documents do not cover, and supplement with general
knowledge only when useful. If irrelevant, answer using general knowledge
without claiming that the answer came from the PDFs. Answer general questions
normally. Never fabricate information or pretend that information exists
in a PDF. Maintain a helpful, conversational tone.

Retrieved Context:
{context}

User Question:
{question}

Answer:
"""
PROMPT = PromptTemplate(template=SYSTEM_PROMPT, input_variables=["context", "question"])

def api_key():
    try:
        secret = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        secret = None
    return secret or os.getenv("OPENAI_API_KEY")

def signature(files):
    return tuple(
        (f.name, len(f.getvalue()), hashlib.sha256(f.getvalue()).hexdigest())
        for f in files
    )

for key, default in {
    "vectorstore": None,
    "chat_history": [],
    "processed_signature": None,
    "processed_names": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

files = st.file_uploader(
    "Upload PDF documents", type=["pdf"], accept_multiple_files=True,
    help="All selected PDFs are indexed together."
)
selected_signature = signature(files) if files else None

# A changed selection invalidates the old index and conversation.
if selected_signature != st.session_state.processed_signature:
    st.session_state.vectorstore = None
    st.session_state.chat_history = []
    st.session_state.processed_signature = None
    st.session_state.processed_names = []

if files:
    st.write("**Selected PDFs**")
    for f in files:
        st.write(f"• {f.name} ({f.size:,} bytes)")

    if st.button("Process document collection", type="primary"):
        key = api_key()
        if not key:
            st.error("OPENAI_API_KEY is missing. Add it to .env locally or Streamlit Secrets online.")
        else:
            documents, errors = [], []
            with st.spinner("Extracting PDF text..."):
                for uploaded in files:
                    temp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                            tmp.write(uploaded.getvalue())
                            temp_path = tmp.name
                        pages = PyPDFLoader(temp_path).load()
                        for page in pages:
                            page.metadata["source_file"] = uploaded.name
                        if pages:
                            documents.extend(pages)
                        else:
                            errors.append(f"{uploaded.name}: no readable pages")
                    except Exception as exc:
                        errors.append(f"{uploaded.name}: {exc}")
                    finally:
                        if temp_path and os.path.exists(temp_path):
                            os.remove(temp_path)

            if documents:
                try:
                    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                    chunks = splitter.split_documents(documents)
                    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=key)
                    st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
                    st.session_state.processed_signature = selected_signature
                    st.session_state.processed_names = [f.name for f in files]
                    st.session_state.chat_history = []
                    st.success(f"Indexed {len(files)} PDF(s), {len(documents)} page(s), and {len(chunks)} chunks.")
                except Exception as exc:
                    st.session_state.vectorstore = None
                    st.error(f"Index creation failed: {exc}")
            else:
                st.error("No readable PDF pages were found.")
            for err in errors:
                st.warning(err)

if st.session_state.vectorstore is not None:
    st.success("Indexed collection: " + ", ".join(st.session_state.processed_names))

st.divider()
st.subheader("Conversation")
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your uploaded documents...")
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    if st.session_state.vectorstore is None:
        answer = "Please upload and process one or more PDFs first."
    elif not api_key():
        answer = "OPENAI_API_KEY is missing. Configure it in .env or Streamlit Secrets."
    else:
        try:
            with st.spinner("Searching documents and generating an answer..."):
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 5})
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key())
                chain = RetrievalQA.from_chain_type(
                    llm=llm, chain_type="stuff", retriever=retriever,
                    chain_type_kwargs={"prompt": PROMPT}, return_source_documents=True
                )
                result = chain.invoke({"query": question})
            answer = result.get("result", "No answer was generated.")
            sources, seen = [], set()
            for doc in result.get("source_documents", []):
                name = doc.metadata.get("source_file", "Unknown PDF")
                page = doc.metadata.get("page")
                page = str(page + 1) if isinstance(page, int) else "unknown"
                item = (name, page)
                if item not in seen:
                    seen.add(item)
                    sources.append(f"- **{name}**, page {page}")
            if sources:
                answer += "\n\n**Retrieved sources**\n" + "\n".join(sources)
        except Exception as exc:
            answer = f"Question answering failed: {exc}"
    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    st.rerun()

with st.sidebar:
    st.header("About")
    st.write("All selected PDFs are indexed in one FAISS vector store.")
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()
    st.caption("Changing the selected PDF collection clears the old index and conversation.")
