from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

splitter = TokenTextSplitter(chunk_size=100, chunk_overlap=10)

data = PyPDFLoader("document loader/chat.pdf")

docs = data.load()

split_docs = splitter.split_documents(docs)

print(split_docs[0].page_content)