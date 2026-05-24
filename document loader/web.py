from langchain_community.document_loaders import WebBaseLoader

url = "https://www.apple.com/"

WebLoader = WebBaseLoader(url)

WebDocs = WebLoader.load()

print(WebDocs[0].page_content)