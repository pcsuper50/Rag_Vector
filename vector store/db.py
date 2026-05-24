from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_mistralai import MistralAIEmbeddings
from dotenv import  load_dotenv

load_dotenv()

from langchain_core.documents import Document

doc = [
    Document(
        page_content="Artificial Intelligence is transforming industries through automation and intelligent systems.",
        metadata={"source": "AI"}
    ),

    Document(
        page_content="Retrieval-Augmented Generation improves LLM accuracy using external knowledge sources.",
        metadata={"source": "LLM"}
    ),

    Document(
        page_content="ChromaDB is a lightweight vector database commonly used in RAG applications.",
        metadata={"source": "RAG"}
    )
]

embeddings = MistralAIEmbeddings(model="mistral-embed")
#embeddings = OpenAIEmbeddings()

vectorstore = Chroma.from_documents(documents=doc, embedding=embeddings,
                                    persist_directory="chroma_db")

#results = vectorstore.similarity_search("What is RAG?", k=1)

results = vectorstore.similarity_search("What is RAG and why we use it?", k=1)

for i in results:
    print(i.page_content)

retrieved_doc = vectorstore.as_retriever()

doc = retrieved_doc.invoke("RAG in AI?")

for i in doc:
    print(i.page_content)

#print(results[0].page_content)