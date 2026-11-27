from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os 
from dotenv import load_dotenv
load_dotenv ()
from rich import print 
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

#creating our tool 
# @tool 
# def web_search (query : str) -> str : 
#     """search the web for recent and reloable information on a topic , titles  , urls and snippets """
#     results = tavily.search(query =  query , max_results = 5 )
#     out = []
#     for r in results['results'] :
#         out.append(
#             f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\r"
#         )
#     return "\n------\n".join(out)
# print(web_search.invoke("what is the recent news of the war ?  "))
from typing import Annotated
from langchain.tools import tool

@tool
def web_search(
    query: Annotated[str, "The search query string to look up on the web."]
) -> str:
    """Search the web for recent and reliable information on a topic (titles, URLs, and snippets)."""
    results = tavily.search(query=query, max_results=5)
    out = []
    for r in results["results"]:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}"
        )
    return "\n------\n".join(out)



#from gemini 
@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"


print(scrape_url.invoke("https://www.cbsnews.com/us-iran-tensions/"))
#     return results 

# print (web_search.invoke("what are the recent news of war ? "))



#jo bhi neeche hai poora gemini made tool hai 
from langchain.tools import tool
import os
import re
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable


@tool
def save_research_pdf(
    topic: str,
    report: str,
    feedback: str,
    scraped_content: str,
    search_results: str
) -> str:
    """Generate a structured, multi-section PDF containing the final research report, critic evaluation, scraped content, and search results."""
    try:
        os.makedirs("reports", exist_ok=True)
        safe_topic = re.sub(r"[^a-zA-Z0-9_-]", "_", topic.strip())[:40]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join("reports", f"{safe_topic}_{timestamp}.pdf")

        doc = SimpleDocTemplate(
            filepath,
            pagesize=A4,
            rightMargin=45,
            leftMargin=45,
            topMargin=50,
            bottomMargin=50,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Title"],
            fontSize=20,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
        )
        subtitle_style = ParagraphStyle(
            "SubTitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#6B7280"),
            spaceAfter=18,
        )
        section_style = ParagraphStyle(
            "SectionHeader",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=14,
            spaceAfter=8,
        )
        body_style = ParagraphStyle(
            "CleanBody",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=15,
            textColor=colors.HexColor("#1F2937"),
            spaceAfter=6,
        )

        story = [
            Paragraph(f"Research Report: {topic}", title_style),
            Paragraph(f"Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", subtitle_style),
            HRFlowable(width="100%", thickness=1, color=colors.HexColor("#D1D5DB")),
            Spacer(1, 10),
        ]

        sections = [
            ("1. Executive Research Report", report),
            ("2. Critic Evaluation & Quality Review", feedback),
            ("3. Deep-Scraped Source Content", scraped_content),
            ("4. Raw Search Results & URLs", search_results),
        ]

        for heading, content in sections:
            story.append(Paragraph(heading, section_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#E5E7EB")))
            story.append(Spacer(1, 6))

            clean_text = (
                str(content)
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )

            for line in clean_text.split("\n"):
                stripped = line.strip()
                if not stripped:
                    story.append(Spacer(1, 4))
                elif stripped.startswith("### "):
                    story.append(Paragraph(f"<b>{stripped[4:]}</b>", body_style))
                elif stripped.startswith("## "):
                    story.append(Paragraph(f"<b><font size='11.5'>{stripped[3:]}</font></b>", body_style))
                elif stripped.startswith("# "):
                    story.append(Paragraph(f"<b><font size='12'>{stripped[2:]}</font></b>", body_style))
                else:
                    formatted = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", stripped)
                    story.append(Paragraph(formatted, body_style))

            story.append(Spacer(1, 12))

        doc.build(story)
        return f"PDF saved successfully at: {os.path.abspath(filepath)}"

    except Exception as e:
        return f"Failed to generate PDF: {str(e)}"