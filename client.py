from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from dotenv import load_dotenv
import asyncio
import os
from pathlib import Path

load_dotenv()

async def main():
    math_path = str(Path("mathserver.py").resolve())
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": [math_path],
                "transport": "stdio",
            },
            "weather": {
                "url": "http://localhost:8000/mcp",
                "transport": "streamable_http",
            }
        }
    )

    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
    tools = await client.get_tools()

    model = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0
    )

    agent = create_agent(
        model=model,
        tools=tools
    )

    response = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "First add 3 and 5, then multiply by 2. "
                        "Also tell me the weather in Lahore."
                    ),
                }
            ]
        }
    )

    print(response["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())