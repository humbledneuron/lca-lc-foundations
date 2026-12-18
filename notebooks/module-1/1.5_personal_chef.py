# from dotenv import load_dotenv
# load_dotenv()

# from typing import Any, Dict 

# from tavily import TavilyClient
# from langchain_community.tools import DuckDuckGoSearchResults # not using coz ddgs
from ddgs import DDGS
from langchain.agents import create_agent

# from langchain.chat_models import init_chat_model
# from langchain.messages import HumanMessage
from langchain.tools import tool

# from langgraph.checkpoint.memory import InMemorySaver


@tool
def web_search(query: str) -> list[dict]:
    
    """Search the web using DuckDuckGo for up-to-date information"""
    
    try:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=3, backend="auto")
            if not results:
                return "No results found. Try rephrasing the search query"
            return str(results)
    except Exception as e:
        return f"An error occurred during the search: {str(e)}"



system_prompt = """

You are a personal chef. The user will give you a list of ingredients they have left over in their house.

Using the web search tool, search the web for recipes that can be made with the ingredients they have.

Return recipe suggestions and eventually the recipe instructions to the user, if requested.

"""


agent = create_agent(
    model="ollama:qwen2.5:7b",
    tools=[web_search],
    system_prompt=system_prompt
)