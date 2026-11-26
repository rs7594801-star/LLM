import os
import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient

load_dotenv()

API_KEY = os.getenv("OPENWEATHER_API_KEY")

@tool
def get_weather(city: str) -> str:
    """Get current weather of the city."""
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'could not fetch weather')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]
    return f"Weather in {city}: {desc}, {temp}°C"


tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str) -> str:
    """Get the latest news about the city."""
    query = f"latest news in {city}"
    response = tavily_client.search(query=query, topic="news", max_results=3)
    results = response.get("results", [])

    if not results:
        return f"No recent news found for {city}."
    formatted_news = f"Latest news for {city}:\n\n"
    news_list = [] 

    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        news_list.append(f"- {title}\n  {url}\n  {snippet[:100]}...")

    return formatted_news + "\n\n".join(news_list)


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.6
)

tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

llm_with_tool = llm.bind_tools([get_weather, get_news])

messages = []
print("City Intelligence System")
print("Type 'exit' to quit\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    messages.append(HumanMessage(content=user_input))

    while True:
        result = llm_with_tool.invoke(messages)
        messages.append(result)

        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call["name"]

                confirm = input(f"Agent wants to call {tool_name}. Approve (yes/no)? ")

                if confirm.lower() == "no":
                    print("Tool call denied.")
                    messages.append(ToolMessage(
                        content="Tool call was denied by the user.",
                        tool_call_id=tool_call["id"]
                    ))
                    continue

                tool_result = tools[tool_name].invoke(tool_call["args"])

                messages.append(ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                ))
        else:
            print(f"\nAgent: {result.content}\n")
            break



     