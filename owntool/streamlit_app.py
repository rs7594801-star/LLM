import os
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from tavily import TavilyClient

load_dotenv()

# --- 1. Tools Setup ---
API_KEY = os.getenv("OPENWEATHER_API_KEY")
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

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
        news_list.append(f"- **{title}**\n  {url}\n  {snippet[:120]}...")

    return formatted_news + "\n\n".join(news_list)


tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

# --- 2. LLM Setup ---
@st.cache_resource
def get_llm():
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.6
    )
    return llm.bind_tools([get_weather, get_news])

llm_with_tool = get_llm()

# --- 3. Streamlit Page & Session State ---
st.set_page_config(page_title="City Intelligence System", page_icon="🌆")
st.title("🌆 City Intelligence System")
st.caption("Ask about current weather or latest news in any city.")

with st.sidebar:
    st.header("Controls")
    auto_approve = st.toggle("Auto-approve tool calls", value=False)
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.pending_ai_msg = None
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_ai_msg" not in st.session_state:
    st.session_state.pending_ai_msg = None

# --- 4. Render Chat History ---
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        with st.chat_message("assistant"):
            st.markdown(msg.content)
    elif isinstance(msg, ToolMessage):
        with st.expander(f"🔧 Tool Output ({msg.name or 'tool'})"):
            st.markdown(msg.content)

# --- 5. Helper to Run Agent Loop ---
def run_agent():
    while True:
        result = llm_with_tool.invoke(st.session_state.messages)

        if result.tool_calls:
            if auto_approve:
                st.session_state.messages.append(result)
                for tool_call in result.tool_calls:
                    tool_name = tool_call["name"]
                    tool_result = tools[tool_name].invoke(tool_call["args"])
                    st.session_state.messages.append(
                        ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tool_call["id"],
                            name=tool_name
                        )
                    )
                continue
            else:
                # Pause execution and wait for user button click
                st.session_state.pending_ai_msg = result
                break
        else:
            st.session_state.messages.append(result)
            st.session_state.pending_ai_msg = None
            break

# --- 6. Human-in-the-Loop Approval UI ---
if st.session_state.pending_ai_msg is not None:
    pending_msg = st.session_state.pending_ai_msg
    with st.chat_message("assistant"):
        st.warning("Agent is requesting permission to run the following tool(s):")
        for tc in pending_msg.tool_calls:
            st.code(f"{tc['name']}({tc['args']})", language="python")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve", use_container_width=True):
                st.session_state.messages.append(pending_msg)
                for tc in pending_msg.tool_calls:
                    tool_name = tc["name"]
                    with st.spinner(f"Running {tool_name}..."):
                        tool_result = tools[tool_name].invoke(tc["args"])
                    st.session_state.messages.append(
                        ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tc["id"],
                            name=tool_name
                        )
                    )
                st.session_state.pending_ai_msg = None
                run_agent()
                st.rerun()

        with col2:
            if st.button("❌ Deny", use_container_width=True):
                st.session_state.messages.append(pending_msg)
                for tc in pending_msg.tool_calls:
                    st.session_state.messages.append(
                        ToolMessage(
                            content="Tool call was denied by the user.",
                            tool_call_id=tc["id"],
                            name=tc["name"]
                        )
                    )
                st.session_state.pending_ai_msg = None
                run_agent()
                st.rerun()

# --- 7. Chat Input ---
if prompt := st.chat_input("Ask about weather or news in a city...", disabled=st.session_state.pending_ai_msg is not None):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Thinking..."):
        run_agent()
    st.rerun()