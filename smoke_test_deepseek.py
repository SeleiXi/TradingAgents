from dotenv import load_dotenv
from langchain_core.tools import tool

from tradingagents.llm_clients import create_llm_client


load_dotenv(".env")


@tool
def ping(name: str) -> str:
    """Echo a short greeting."""
    return f"hello {name}"


client = create_llm_client(provider="deepseek", model="deepseek-chat")
llm = client.get_llm()

plain = llm.invoke(
    [("system", "You are a concise assistant."), ("human", "Reply with exactly OK")]
)
print("plain:", plain.content)

tool_llm = llm.bind_tools([ping])
tool_resp = tool_llm.invoke([("human", "Call the ping tool with name=world")])
print("tool_called:", bool(getattr(tool_resp, "tool_calls", None)))
if getattr(tool_resp, "tool_calls", None):
    print("tool_name:", tool_resp.tool_calls[0]["name"])
    print("tool_args:", tool_resp.tool_calls[0]["args"])
