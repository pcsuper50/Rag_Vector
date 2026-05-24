from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = MistralAIEmbeddings(model="mistral-embed")

vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

retriver = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)


llm = ChatMistralAI(model="mistral-small-2506")

#Prompt template

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", 
        """You are a helpful assistant.
        Use only Provie context to answer the question.
        
        If the answer not present in the context,
        say: "I COuld not find the answer in the question."
        """),
        (
            "human",
            """Context: {context}

            Question:
            {question}
            """
        )

    ]
)

print("Rag System Created")

print("Press 0 to exit")

while True:
    query = input("You :  ")
    if query == "0":
        break


    docs = retriver.invoke(query)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )


    final_prompt = prompt.invoke({
        "context":context,
        "question":query
    })



    response = llm.invoke(final_prompt)

    print(f"\n AI : {response.content}")



