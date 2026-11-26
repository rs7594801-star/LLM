import os
import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from langchain.agents import create_agent 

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

  
agent  = create_agent(
    llm , 
    tools = [get_weather , get_news] , 
    system_prompt= "you are a helpful city assistant. "
)

print ("city agent | TYPE EXIT TO QUIT ")

while True :
    user_input =  input("you : ")
    if user_input.lower() == "exit" :
        break 

    result = agent.invoke({
        "messages" : [{"role" : "user" , "content" : user_input}]
    })


# print(response)

    print("Agent:", result["messages"][-1].content) 