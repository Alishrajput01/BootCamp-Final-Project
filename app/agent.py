
from dotenv import load_dotenv
import os

# Option 1: load from .env
load_dotenv()  

# Option 2: directly set the API key in code (not recommended for production)
os.environ["TAVILY_API_KEY"] = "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"


print("TAVILY_API_KEY:", os.getenv("TAVILY_API_KEY"))

from langchain_community.llms import HuggingFacePipeline
from langchain_community.tools.tavily_search import TavilySearchResults
from transformers import pipeline
from app.rag import get_retriever
from langgraph.graph import StateGraph, END

# Load local model (DistilGPT2 is small; you can switch later)
pipe = pipeline("text-generation", model="distilgpt2", max_new_tokens=200)
llm = HuggingFacePipeline(pipeline=pipe)

# Tools
retriever = get_retriever()
web_search = TavilySearchResults()

# Define agent state
class AgentState(dict):
    pass

# Router function
def router(state: AgentState):
    query = state["query"].lower()
    if "course" in query or "prerequisite" in query or "catalog" in query:
        return "course"
    else:
        return "web"

# Course retriever node
def course_node(state: AgentState):
    docs = retriever.get_relevant_documents(state["query"])
    state["context"] = "\n".join([d.page_content for d in docs[:3]])
    return state

# Web search node
def web_node(state: AgentState):
    results = web_search.run(state["query"])
    state["context"] = results
    return state

# Generation node
def generate_node(state: AgentState):
    prompt = f"Question: {state['query']}\nContext: {state['context']}\nAnswer clearly:"
    state["answer"] = llm(prompt)
    return state

# Build graph
# Build graph
# Build graph
def build_agent():
    graph = StateGraph(AgentState)

    # Add ALL nodes first
    graph.add_node("router", router)  # <-- must add router as a node
    graph.add_node("course", course_node)
    graph.add_node("web", web_node)
    graph.add_node("generate", generate_node)

    # Add conditional edges
    graph.add_conditional_edges("router", router, {"course": "course", "web": "web"})

    # Add normal edges
    graph.add_edge("course", "generate")
    graph.add_edge("web", "generate")
    graph.add_edge("generate", END)

    # Entry point
    graph.set_entry_point("router")

    return graph.compile()
