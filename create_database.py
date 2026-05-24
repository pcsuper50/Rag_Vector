from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv


load_dotenv()



data = PyPDFLoader("document loader/deep_learning.pdf")
doc = data.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = splitter.split_documents(doc)

embeddings = MistralAIEmbeddings(model="mistral-embed")

vectorstore = Chroma.from_documents(documents=split_docs, embedding=embeddings,
                                    persist_directory="chroma_db")


