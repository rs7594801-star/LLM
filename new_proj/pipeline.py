# from agents import writer_chain , build_reader_agent , build_search_agent , critic_chain 

# def run_research_pipeline (topic : str) -> dict :
#     state ={} 

#     #search agent workinh 

#     # print( )
#     print("\n"+" ="*50)
#     print("step 1 - search agent is working ...")
#     print("="*50)

#     #now creating search agent 
#     search_agent = build_search_agent()
#     search_agent.invoke({

#         "messages" : [("user" , f"find recent ,  reliable  and detailed information abput : {topic}")]
#     })
#     state["search_results"] = search_result['messages'][-1].content

#     print("\n search result ",state['search_results'])

#     print("\n"+" ="*50)
#     print("step 2 - search agent is working ...")
#     print("="*50)

#     reader_agent = build_reader_agent()
#     reader_result  = reader_agent.invoke({
#         "messages" : [("user" , 
#                        f"based on the following search result about  '{topic}' ,"
#                        f"pich the most relevent url and scrape it fr deeper content .\n\n"
#                        f"search results :\n{state['search_results'][:800]}"
#         )]

#     })

#     state['scraped_content'] = reader_result['messages'][-1].content
#     print("\nscrapped content : \n" , state['scraped_content'])



#     print("\n"+" ="*50)
#     print("step 2 - search agent is working ...")
#     print("="*50)

#     research_combined = (
#         f"SEARCH RESULTS : \N {state['search_results']} \n\n"
#         f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
#     )

#     state["report"] = writer_chain.invoke({
#         "topic" : topic ,
#         "research" :research_combined
#     })

#     print("FINAL REPORT \N" , state["report"])



# #now about the critic propmt 

#     print("\n"+" ="*50)
#     print("step 2 - search agent is working ...")
#     print("="*50)


#     state["feedback"] = critic_chain.invoke({
#          "report"  :   state ['report']
#     })
#     print("\ critic report \n " , state['feedback'])
#     return state 



# if __name__ == "__main__" : 
#     topic = input("\n enter a research topic ")
#     run_research_pipeline(topic)




from agents import writer_chain, build_reader_agent, build_search_agent, critic_chain
from tools import save_research_pdf


def run_research_pipeline(topic: str) -> dict:
    state = {}

    # Step 1: Search Agent
    print("\n" + "=" * 50)
    print("Step 1 - Search agent is working...")
    print("=" * 50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user", f"Find recent, reliable, and detailed information about: {topic}")]
    })
    state["search_results"] = search_result["messages"][-1].content
    print("\nSearch results:\n", state["search_results"])

    # Step 2: Reader Agent
    print("\n" + "=" * 50)
    print("Step 2 - Reader agent is working...")
    print("=" * 50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [(
            "user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search results:\n{state['search_results'][:2500]}"
        )]
    })
    state["scraped_content"] = reader_result["messages"][-1].content
    print("\nScraped content:\n", state["scraped_content"])

    # Step 3: Writer Chain
    print("\n" + "=" * 50)
    print("Step 3 - Writer agent is working...")
    print("=" * 50)

    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })
    print("\nFINAL REPORT:\n", state["report"])

    # Step 4: Critic Chain
    print("\n" + "=" * 50)
    print("Step 4 - Critic agent is working...")
    print("=" * 50)

    # Note: If using the enhanced critic_prompt, include "topic" and "research" here too.
    state["feedback"] = critic_chain.invoke({
        "topic": topic,
        "research": research_combined,
        "report": state["report"]
    })
    print("\nCRITIC REPORT:\n", state["feedback"])

    # return state
# Step 5: PDF Export Tool
    print("\n" + "=" * 50)
    print("Step 5 - Generating structured PDF report...")
    print("=" * 50)

    state["pdf_path"] = save_research_pdf.invoke({
        "topic": topic,
        "report": state["report"],
        "feedback": state["feedback"],
        "scraped_content": state["scraped_content"],
        "search_results": state["search_results"],
    })
    print("\n", state["pdf_path"])

    return state


if __name__ == "__main__":
    topic = input("\nEnter a research topic: ")
    run_research_pipeline(topic)


