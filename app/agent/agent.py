from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from app.agent.tools import duckduckgo_search, tavily_search, python_tool
from app.agent.memory import get_memory
from app.agent.middleware import (
    dynamic_model_selection,
    custom_prompt,
    handle_tool_error,
    pii_guard,
    human_guard
)
from app.agent.rag import build_rag

def build_agent():

    llm = ChatOpenAI(model="gpt-4o-mini")

    rag_tool = build_rag()

    agent = create_agent(
        model=llm,
        tools=[
            duckduckgo_search,
            tavily_search,
            python_tool,
            rag_tool
        ],
        checkpointer=get_memory(),
        middleware=[
            dynamic_model_selection,
            custom_prompt,
            handle_tool_error,
            pii_guard,
            human_guard
        ],
        debug=True
    )

    return agent