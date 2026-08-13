import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import ChatMistralAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma


# ==========================================
# Configuration
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="RAG Book Assistant",
    page_icon="📚"
)

st.title("📚 RAG Book Assistant")
st.write("Upload a PDF and ask questions about it.")


# ==========================================
# Constants
# ==========================================

CHROMA_PATH = "chroma-db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ==========================================
# Upload PDF
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)


# ==========================================
# Create Vector Database
# ==========================================

if uploaded_file:

    if st.button("Create Vector Database"):

        with st.spinner("Creating vector database..."):

            # Save uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())
                pdf_path = temp_file.name

            try:

                # -----------------------------
                # Load PDF
                # -----------------------------

                loader = PyPDFLoader(pdf_path)
                documents = loader.load()

                st.write(f"Loaded {len(documents)} pages.")

                # -----------------------------
                # Split PDF
                # -----------------------------

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(documents)

                st.write(f"Created {len(chunks)} chunks.")

                # -----------------------------
                # Embeddings
                # -----------------------------

                embeddings = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL
                )

                # -----------------------------
                # Create ChromaDB
                # -----------------------------

                Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory=CHROMA_PATH
                )

                st.success("Vector database created successfully!")

                # Remember that database exists
                st.session_state["db_created"] = True

            finally:

                # Delete temporary PDF
                if os.path.exists(pdf_path):
                    os.remove(pdf_path)


# ==========================================
# Load Vector Database
# ==========================================

if os.path.exists(CHROMA_PATH):

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    # ======================================
    # Retriever
    # ======================================

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 4
        }
    )

    # ======================================
    # Mistral
    # ======================================

    llm = ChatMistralAI(
        model="mistral-small-2506"
    )

    # ======================================
    # Prompt
    # ======================================

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a helpful AI assistant.

Answer the question using ONLY the provided context.

If the answer is not present in the context, say:

"I could not find the answer in the document."

Do not use outside knowledge.
Do not make up information.
"""
            ),
            (
                "human",
                """
Context:
{context}

Question:
{question}
"""
            )
        ]
    )

    # ======================================
    # Question UI
    # ======================================

    st.divider()

    st.subheader("Ask a Question")

    query = st.text_input(
        "Enter your question"
    )

    if query:

        with st.spinner("Searching the document..."):

            # Retrieve
            docs = retriever.invoke(query)

            # Build context
            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            # Create prompt
            final_prompt = prompt.invoke(
                {
                    "context": context,
                    "question": query
                }
            )

            # Ask Mistral
            response = llm.invoke(final_prompt)

        st.subheader("AI Answer")
        st.write(response.content)