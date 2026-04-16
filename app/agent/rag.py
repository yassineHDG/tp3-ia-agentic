from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool

def build_rag():

    texts = [
        "AI agents combine reasoning and tools",
        "RAG allows retrieval of external knowledge",
        "LangChain enables building intelligent agents"
    ]

    embeddings = OpenAIEmbeddings()
    db = FAISS.from_texts(texts, embeddings)

    retriever = db.as_retriever(search_kwargs={"k": 3})

    rag_tool = create_retriever_tool(
        retriever,
        name="rag_search",
        description="Search knowledge base"
    )

    return rag_tool