from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(separator="", chunk_size=10, chunk_overlap=1)

data = TextLoader("document loader/note.txt")

#doc = data.load()
# print(doc[0])

split_docs = splitter.split_documents(data.load())

for i in split_docs:
    print(i.page_content)

#print(len(split_docs))