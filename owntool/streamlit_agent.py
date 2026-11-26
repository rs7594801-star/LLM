import os, requests, streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from tavily import TavilyClient

load_dotenv()
API_KEY = os.getenv("OPENWEATHER_API_KEY")
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_weather(city: str) -> str:
    """Get current weather of the city."""
    data = requests.get(f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric").json()
    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'could not fetch weather')}"
    return f"Weather in {city}: {data['weather'][0]['description']}, {data['main']['temp']}°C"

@tool
def get_news(city: str) -> str:
    """Get the latest news about the city."""
    results = tavily_client.search(query=f"latest news in {city}", topic="news", max_results=3).get("results", [])
    if not results:
        return f"No recent news found for {city}."
    return f"Latest news for {city}:\n\n" + "\n\n".join(
        f"- **{r.get('title', 'No title')}**\n  {r.get('url', '')}\n  {r.get('content', '')[:100]}..." for r in results
    )

tools = {"get_weather": get_weather, "get_news": get_news}

@st.cache_resource
def get_llm():
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0.6).bind_tools([get_weather, get_news])

st.set_page_config(page_title="City Intelligence", page_icon="🌐")
st.title("🌐 City Intelligence System")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)

with st.sidebar:
    auto_approve = st.toggle("Auto-approve tools", value=False)
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.update(messages=[], pending=None)
        st.rerun()

def run_agent():
    while True:
        res = get_llm().invoke(st.session_state.messages)
        if res.tool_calls and not auto_approve:
            st.session_state.pending = res
            break
        st.session_state.messages.append(res)
        if not res.tool_calls:
            st.session_state.pending = None
            break
        for tc in res.tool_calls:
            out = tools[tc["name"]].invoke(tc["args"])
            st.session_state.messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"], name=tc["name"]))

for m in st.session_state.messages:
    if isinstance(m, HumanMessage):
        st.chat_message("user").markdown(m.content)
    elif isinstance(m, AIMessage) and m.content:
        st.chat_message("assistant").markdown(m.content)
    elif isinstance(m, ToolMessage):
        with st.expander(f"🔧 {m.name}"):
            st.markdown(m.content)

if st.session_state.pending:
    with st.chat_message("assistant"):
        st.warning(f"Approve tool call(s): {[tc['name'] for tc in st.session_state.pending.tool_calls]}?")
        c1, c2 = st.columns(2)
        if c1.button("✅ Approve", use_container_width=True) or c2.button("❌ Deny", use_container_width=True):
            approved = "Approve" in st.session_state  # handled via click order below 