from langchain.tools import tool
from ddgs import DDGS
from langchain_experimental.tools import PythonREPLTool

@tool
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo."""
    ddgs = DDGS()
    results = ddgs.text(query, max_results=3)
    return str(results)

# Tavily
from langchain_tavily import TavilySearch

tavily_tool = TavilySearch(max_results=3)

@tool
def tavily_search(query: str) -> str:
    return tavily_tool.invoke({"query": query})

# Python REPL
python_tool = PythonREPLTool()