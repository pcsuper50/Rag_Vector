import os
import tempfile

import streamlit as st

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_mistralai import (
    MistralAIEmbeddings,
    ChatMistralAI
)

from langchain_core.prompts import ChatPromptTemplate

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================
# LOAD ENV VARIABLES
# ==========================================

load_dotenv()

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG PDF Chatbot")
st.write("Upload PDFs and ask questions from your documents.")

# ==========================================
# EMBEDDING MODEL
# ==========================================

embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

# ==========================================
# LLM
# ==========================================

llm = ChatMistralAI(
    model="mistral-small-2506"
)

# ==========================================
# PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a helpful AI assistant.

            Use ONLY the provided context to answer.

            If the answer is not found in the context,
            say:
            "I could not find the answer in the document."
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

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_files = st.file_uploader(
    "Upload PDF Files",
    type="pdf",
    accept_multiple_files=True
)

# ==========================================
# PROCESS BUTTON
# ==========================================

if st.button("Create Knowledge Base"):

    if uploaded_files:

        all_docs = []

        for uploaded_file in uploaded_files:

            # Save temp PDF
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp_file:

                tmp_file.write(uploaded_file.read())

                temp_path = tmp_file.name

            # Load PDF
            loader = PyPDFLoader(temp_path)

            docs = loader.load()

            all_docs.extend(docs)

        # ==========================================
        # SPLIT DOCUMENTS
        # ==========================================

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        split_docs = splitter.split_documents(all_docs)

        # ==========================================
        # CREATE VECTOR STORE
        # ==========================================

        vectorstore = Chroma.from_documents(
            documents=split_docs,
            embedding=embedding_model,
            persist_directory="chroma_db"
        )

        st.success("Knowledge Base Created Successfully!")

# ==========================================
# LOAD VECTOR STORE
# ==========================================

if os.path.exists("chroma_db"):

    vector_store = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5
        }
    )

    # ==========================================
    # CHAT SECTION
    # ==========================================

    query = st.text_input(
        "Ask a question from your PDFs"
    )

    if st.button("Ask"):

        if query:

            # Retrieve docs
            docs = retriever.invoke(query)

            # Build context
            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            # Final prompt
            final_prompt = prompt.invoke(
                {
                    "context": context,
                    "question": query
                }
            )

            # LLM response
            response = llm.invoke(final_prompt)

            # Display answer
            st.subheader("Answer")

            st.write(response.content)

            # Show retrieved chunks
            with st.expander("Retrieved Context"):

                for i, doc in enumerate(docs):

                    st.write(f"### Chunk {i+1}")

                    st.write(doc.page_content)

                    st.divider()