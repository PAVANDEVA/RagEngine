from langchain_ollama import ChatOllama
from app.github_mcp_client import answer_with_github

async def answers(user_input: str):

    return  await answer_with_github(user_input)
     