import streamlit as st
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing_extensions import Literal
import openai 
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
import os
import requests
import json

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
client = openai.OpenAI(api_key=api_key)


# Define state structure to track input, decision, and output
class State(TypedDict):
    input: str  
    decision: str  
    output: str 

# Function to determine which tool to use
def get_router_response(input_text: str) -> str:
    """Uses AI model to categorize input as news, web, or general."""
    response = client.chat.completions.create(model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Route the input to 'news', 'web', or 'general' based on its theme. If unsure, default to 'web'."},
        {"role": "user", "content": input_text},
    ])
    research_tool = response.choices[0].message.content.strip().lower()
    return research_tool if research_tool in ["news", "web", "general"] else "web"

# Define output generation for news research
def generate_news_research(state: State):
    """Fetch news articles from NewsAPI.org based on the input query."""

    query = state["input"]
    url = f"https://newsapi.org/v2/everything?q={query}&sortBy=publishedAt&language=en&apiKey={NEWS_API_KEY}"
    
    try:
        response = requests.get(url)
        data = response.json()
                
        if response.status_code != 200 or "articles" not in data:
            return {"output": f"Error fetching news: {data.get('message', 'Unknown error')}", "decision": "news"}
        
        # Format top 3 articles
        articles = data["articles"][:3]
        print("NEWS ARTICLES:")
        print(json.dumps(articles, indent=4))

        summary = "\n\n".join(
            #[f"{a['title']} ({a['source']['name']})\n{a['url']}" for a in articles]
            [f"{a['content']}" for a in articles]
        )
        return {"output": summary if summary else "No articles found.", "decision": "news"}
    
    except Exception as e:
        print(e)
        return {"output": f"Exception occurred while fetching news: {e}", "decision": "news"}
    

# Define output generation for web research
def generate_web_research(state: State):
    """Fetch web results from DuckDuckGo using DDGS."""
    query = state["input"]
    
    try:
        search = DuckDuckGoSearchRun()
        result = search.invoke(query)
        print("RESULT FROM WEB SEARCH:")
        print(result)
        return {"output": result if result else "No web results found.", "decision": "web"}

    except Exception as e:
        print("ERROR")
        print(e)
        return {"output": f"Exception occurred while fetching web results: {e}", "decision": "web"}
    

# Define output for general response, which uses both news and web research
def generate_general_response(state: State):
    """Fetch both news + web results, then summarize with GPT."""

    print("generate_general_response..........")

    query = state["input"]

    # Step 1: Fetch news results
    news_results = generate_news_research(state)["output"]

    # Step 2: Fetch web results
    web_results = generate_web_research(state)["output"]

    # Step 3: Summarize with GPT
    try:
        combined_text = f"News Results:\n{news_results}\n\nWeb Results:\n{web_results}"
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that summarizes research."},
                {"role": "user", "content": f"Summarize the following findings about '{query}' in a clear, concise way:\n\n{combined_text}"}
            ],
            max_tokens=500
        )
        summary = response.choices[0].message.content.strip()
        return {"output": summary, "decision": "general"}
    
    except Exception as e:
        return {"output": f"Exception occurred while summarizing: {e}", "decision": "general"}
    

# Define generation of conversational response based on the research
def generate_conversational_response(state: State):
    """Wraps raw research into a conversational answer."""
    query = state["input"]
    research = state["output"]

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Use the provided research to respond conversationally, clearly, and helpfully."
                },
                {
                    "role": "user",
                    "content": f"User asked: {query}\n\nHere is research:\n{research}\n\nPlease give a clear, conversational answer."
                }
            ],
            max_tokens=400
        )

        return {
            "output": response.choices[0].message.content.strip(),
            "decision": state["decision"]  # keep track of the original route
        }
    
    except Exception as e:
        return {
            "output": f"Error generating conversational response: {e}\n\nRaw research:\n{research}",
            "decision": state["decision"]
        }
    

# Define how the state will be routed (returns a 'decision')
def route_request(state: State):
    """Determines the research method and routes accordingly."""
    decision = get_router_response(state["input"])
    return {"decision": decision}

# Define how the 'decision' will map to a node
def route_decision(state: State):
    """Maps the decision to the correct function."""
    return {
        "news": "generate_news_research",
        "web": "generate_web_research",
        "general": "generate_general_response",
    }.get(state["decision"], "generate_web_research") # return the state["decision"], but if that's falsy, return "generate_web_research"


# Build LangGraph workflow
def build_workflow():
    """Constructs the LangGraph workflow."""

    workflow = StateGraph(State)

    # Research nodes
    workflow.add_node("generate_news_research", generate_news_research)
    workflow.add_node("generate_web_research", generate_web_research)
    workflow.add_node("generate_general_response", generate_general_response)

    # Router + final conversationalizer
    workflow.add_node("route_request", route_request)
    workflow.add_node("generate_conversational_response", generate_conversational_response)

    # Flow: START → route_request → (news/web/general) → conversational → END
    workflow.add_edge(START, "route_request")

    workflow.add_conditional_edges(
        "route_request",
        route_decision,
        {
            "generate_news_research": "generate_news_research",
            "generate_web_research": "generate_web_research",
            "generate_general_response": "generate_general_response",
        },
    )

    # All research nodes funnel into conversationalizer
    workflow.add_edge("generate_news_research", "generate_conversational_response")
    workflow.add_edge("generate_web_research", "generate_conversational_response")
    workflow.add_edge("generate_general_response", "generate_conversational_response")

    # Conversationalizer is the last step before END
    workflow.add_edge("generate_conversational_response", END)

    return workflow.compile()


def run_streamlit_app():
    """Creates an interactive UI for research generation."""
    st.title("News & Web Research Generator")
    user_input = st.text_input("Enter your research topic", "")

    if st.button("Generate Research"):
        if user_input:
            workflow = build_workflow()
            state = workflow.invoke({"input": user_input})
            st.subheader("Detected approach:")
            st.write(state["decision"].capitalize())
            st.subheader("Generated Research:")
            st.write(state["output"])

if __name__ == "__main__":
    run_streamlit_app()

