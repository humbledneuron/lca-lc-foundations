from dotenv import load_dotenv

load_dotenv()

import os

# from typing import Any, Dict
# from tavily import TavilyClient
from ddgs import DDGS
from mcp.server.fastmcp import FastMCP
from requests import get

# Force CUDA to only see your primary NVIDIA dGPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Initializes the MCP server instance named "mcp_server"
mcp = FastMCP("mcp_server")

# tavily_client = TavilyClient()                            

# Registers web_search as an executable function that an LLM can call
@mcp.tool()
def web_search(query: str) -> list[dict]:
    """Search the web using DuckDuckGo for up-to-date information"""
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=3, backend="auto")
            if not results:
                return "No results found. Try rephrasing the search query"
            return results
    except Exception as e:
        return f"An error occurred during the search: {e}"
# def search_web(query: str) -> Dict[str, Any]:
#     """Search the web for information"""
#     results = tavily_client.search(query)
#     return results

# Resources - provide access to langchain-ai repo files
# Registers a read-only data endpoint identified by a custom URI (github://langchain-ai/...).
@mcp.resource("github://langchain-ai/langchain-mcp-adapters/main/README.md")
def github_file():
    """
    Resource for accessing langchain-ai/langchain-mcp-adapters/README.md file

    """
    url = f"https://raw.githubusercontent.com/langchain-ai/langchain-mcp-adapters/main/README.md"
    try:
        resp = get(url)
        return resp.text
    except Exception as e:
        return f"Error: {str(e)}"


# Prompt template
# Registers a reusable system prompt template stored on the server so clients don't have to hardcode instructions.
@mcp.prompt()
def prompt():
    """Analyze data from a langchain-ai repo file with comprehensive insights"""
    return """
    You are a helpful assistant that answers user questions about LangChain, LangGraph and LangSmith.

    You can use the following tools/resources to answer user questions:
    - search_web: Search the web for information
    - github_file: Access the langchain-ai repo files

    If the user asks a question that is not related to LangChain, LangGraph or LangSmith, you should say "I'm sorry, I can only answer questions about LangChain, LangGraph and LangSmith."

    You may try multiple tool and resource calls to answer the user's question.

    You may also ask clarifying questions to the user to better understand their question.
    """

if __name__ == "__main__":
    mcp.run(transport="stdio")