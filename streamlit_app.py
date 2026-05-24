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
# STREAMLIT SETTINGS
# ==========================================

st.set_option("server.headless", True)

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

# ==========================================
# LOAD ENV
# ==========================================

load_dotenv()

# ==========================================
# SESSION STATE
# ==========================================

if "db_created" not in st.session_state:
    st.session_state.db_created = False

# ==========================================
# CACHE MODELS
# ==========================================

@st.cache_resource
def load_embedding_model():

    return MistralAIEmbeddings(
        model="mistral-embed"
    )


@st.cache_resource
def load_llm():

    return ChatMistralAI(
        model="mistral-small-2506"
    )


embedding_model = load_embedding_model()

llm = load_llm()

# ==========================================
# PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a helpful AI assistant.

            Use ONLY the provided context
            to answer the question.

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
# UI
# ==========================================

st.title("📚 RAG PDF Chatbot")

st.write(
    "Upload PDFs and ask questions from your documents."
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
# CREATE KNOWLEDGE BASE
# ==========================================

if st.button("Create Knowledge Base"):

    if uploaded_files:

        with st.spinner("Creating Knowledge Base..."):

            all_docs = []

            for uploaded_file in uploaded_files:

                # Save temporary file
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as tmp_file:

                    tmp_file.write(
                        uploaded_file.read()
                    )

                    temp_path = tmp_file.name

                # Load PDF
                loader = PyPDFLoader(temp_path)

                docs = loader.load()

                all_docs.extend(docs)

            # ==========================================
            # TEXT SPLITTING
            # ==========================================

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            split_docs = splitter.split_documents(
                all_docs
            )

            # ==========================================
            # CREATE CHROMA DB
            # ==========================================

            vectorstore = Chroma.from_documents(
                documents=split_docs,
                embedding=embedding_model,
                persist_directory="./chroma_db"
            )

            st.session_state.db_created = True

            st.success(
                "Knowledge Base Created Successfully!"
            )

# ==========================================
# LOAD VECTOR STORE
# ==========================================

if (
    st.session_state.get("db_created", False)
    or os.path.exists("./chroma_db")
):

    vector_store = Chroma(
        persist_directory="./chroma_db",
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
    # USER QUERY
    # ==========================================

    query = st.text_input(
        "Ask a question from your PDFs"
    )

    if st.button("Ask"):

        if query:

            with st.spinner("Thinking..."):

                # ==========================================
                # RETRIEVE DOCS
                # ==========================================

                docs = retriever.invoke(query)

                # ==========================================
                # CONTEXT
                # ==========================================

                context = "\n\n".join(
                    [doc.page_content for doc in docs]
                )

                # ==========================================
                # FINAL PROMPT
                # ==========================================

                final_prompt = prompt.invoke(
                    {
                        "context": context,
                        "question": query
                    }
                )

                # ==========================================
                # LLM RESPONSE
                # ==========================================

                response = llm.invoke(final_prompt)

                # ==========================================
                # OUTPUT
                # ==========================================

                st.subheader("Answer")

                st.write(response.content)

                # ==========================================
                # SHOW RETRIEVED CHUNKS
                # ==========================================

                with st.expander(
                    "Retrieved Context"
                ):

                    for i, doc in enumerate(docs):

                        st.write(
                            f"### Chunk {i+1}"
                        )

                        st.write(
                            doc.page_content
                        )

                        st.divider()