
import httpx
import os
import asyncio
import json

from mcp import Client
from dotenv import load_dotenv
from mcp.client.streamable_http import streamable_http_client
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage
from pydantic import BaseModel
from typing import List


load_dotenv()

headers = {
    "Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}"
}


class Repository(BaseModel):
    name: str
    description: str
    stars: int
    url: str


class GitHubResponse(BaseModel):
    summary: str
    repositories: List[Repository]


async def answer_with_github(user_input: str):

    async with httpx.AsyncClient(
        headers=headers
    ) as client:

        transport = streamable_http_client(
            url=os.getenv("GITHUB_API_URL"),
            http_client=client
        )

        async with Client(transport) as mcp_client:

            # Step 1: Discover MCP tools
            tools = await mcp_client.list_tools()

            search_tool = next(
                tool for tool in tools.tools
                if tool.name == "search_repositories"
            )

            # Step 2: Expose MCP tool to Llama
            available_tools = [
                    {
                        "type": "function",
                         "function": {
                             "name": tool.name,
                             "description": tool.description,
                            "parameters": tool.input_schema
                             }
                    }
                    for tool in tools.tools
            ]

            # Step 3: Initialize Llama
            llm = ChatOllama(
                model=os.getenv("LLM_MODEL")
            )

            llama_tool_bindings = llm.bind_tools(available_tools)

            # Step 4: First Llama invocation
            response = await llama_tool_bindings.ainvoke(
                user_input
            )

            # Step 5: Execute MCP tools
            tool_messages = []

            for tool_call in response.tool_calls:

                result = await mcp_client.call_tool(
                    tool_call["name"],
                    tool_call["args"]
                )

                # Step 6: Extract MCP response
                github_data = result.structured_content

                print("GitHub data:", github_data)

                # Step 7: Convert MCP result into ToolMessage
                tool_message = ToolMessage(
                    content=json.dumps(
                        github_data,
                        ensure_ascii=False,
                        default=str
                    ),
                    tool_call_id=tool_call["id"]
                )

                tool_messages.append(tool_message)

            # Step 8: Prepare conversation
            messages = [
                HumanMessage(content=user_input),
                response,
                *tool_messages
            ]

            # Step 9: Configure structured JSON output
            structured_llm = llm.with_structured_output(
                GitHubResponse
            )

            # Step 10: Send MCP result to Llama
            final_response = await structured_llm.ainvoke(
                messages
            )

            # Step 11: Return structured JSON
            return final_response.model_dump()


if __name__ == "__main__":

    answer = asyncio.run(
        answer_with_github(
            "Find the top 5 FastAPI repositories on GitHub based on stars"
        )
    )

    print(json.dumps(answer, indent=2))
