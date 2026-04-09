import streamlit as st
import tempfile
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

import voice
from voice import speech_to_text

# Page settings
st.set_page_config(page_title="Local AI Chatbot", layout="wide")

st.title("🤖 Local AI PDF Chatbot")

# -----------------------------
# SESSION STATES
# -----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "llm" not in st.session_state:
    st.session_state.llm = ChatOllama(
        model="phi3",
        temperature=0
    )

# -----------------------------
# SIDEBAR FILE UPLOAD
# -----------------------------

with st.sidebar:

    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file and st.button("Process PDF"):

        with st.spinner("Processing PDF..."):

            temp_file = tempfile.NamedTemporaryFile(delete=False)
            temp_file.write(uploaded_file.read())
            temp_file.close()

            loader = PyPDFLoader(temp_file.name)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1500,
                chunk_overlap=200
            )

            chunks = splitter.split_documents(docs)

            embeddings = OllamaEmbeddings(
                model="nomic-embed-text"
            )

            vectorstore = FAISS.from_documents(
                chunks,
                embeddings
            )

            st.session_state.vectorstore = vectorstore

            st.success("PDF processed successfully!")

# -----------------------------
# DISPLAY CHAT HISTORY
# -----------------------------

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# TEXT INPUT
# -----------------------------

prompt = st.chat_input("Ask your question")

# -----------------------------
# VOICE INPUT
# -----------------------------

voice_prompt = None

if st.button("🎤 Speak"):

    with st.spinner("Listening..."):
        voice_prompt = speech_to_text()

    st.write("You said:", voice_prompt)

# If voice used
if voice_prompt:
    prompt = voice_prompt

# -----------------------------
# CHATBOT LOGIC
# -----------------------------

if prompt:

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            if st.session_state.vectorstore:

                qa = RetrievalQA.from_chain_type(
                    llm=st.session_state.llm,
                    retriever=st.session_state.vectorstore.as_retriever(
                        search_kwargs={"k": 2}
                    )
                )

                result = qa.invoke({"query": prompt})
                response = result["result"]

            else:

                response = st.session_state.llm.invoke(prompt).content

            st.markdown(response)

            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )