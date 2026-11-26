from langchain.agents import create_agent 
from langchain_groq import ChatGroq
from dotenv import load_dotenv 
from langchain_core.prompts import ChatMessagePromptTemplate, ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

from tools import web_search , scrape_url 

import os 

from rich import print 

llm = ChatGroq(
    model="openai/gpt-oss-120b",  # replace with an active ID from your list above
    temperature=0,
    max_retries=3
)

#agents , this is the very first agent 
def build_search_agent():
    return create_agent(
        model = llm ,
        tools = [web_search]

)

#and the second agent 
def build_reader_agent():
    return create_agent (
        model = llm ,
        tools = [scrape_url]
    )


#runnables as a writer chain 
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])


writer_chain = writer_prompt | llm | StrOutputParser ()

#critic prompt 
# critic_chain from gemini 

critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a sharp, objective research editor and fact-checker. "
        "Evaluate reports strictly against the original topic and provided source material. "
        "Flag unsupported claims, shallow analysis, or missing citations, and provide concrete revision instructions.",
    ),
    (
        "human",
        """Review the research report below against the target topic and raw research gathered.

Topic: {topic}

Source Research:
{research}

Draft Report:
{report}

Evaluate based on:
1. Factual Accuracy & Grounding (Are all claims backed by the source research without hallucinations?)
2. Depth & Insight (Are the key findings analytical rather than superficial summaries?)
3. Structure & Clarity (Does it cleanly include Introduction, at least 3 Key Findings, Conclusion, and valid Sources?)

Respond in this exact format:

Score: X/10
Verdict: [PASS if Score >= 8, else REVISE]

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

Actionable Revision Instructions:
1. ...
2. ...""",
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()