import gradio as gr
from typing import Dict
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Define the query type
from typing import TypedDict

class Query(TypedDict):
    query: str
    category: str
    sentiment: str
    response: str

# Initialize LLM
llm = ChatGroq(
    temperature=0,
    groq_api_key="YOUR_GROQ_API_KEY",
    model_name="llama-3.3-70b-versatile"
)

# Functions for workflow
def categorize(state: Query) -> Query:
    prompt = ChatPromptTemplate.from_template(
        "Categorize the following customer query into one of three categories: "
        "Technical, Billing ,General. Query:{query}"
    )
    chain = prompt | llm
    category = chain.invoke({"query": state['query']}).content
    return {"category": category}

def analyze_sentiment(state: Query) -> Query:
    prompt = ChatPromptTemplate.from_template(
        "Analyze the sentiment of the following customer query. "
        "Respond with either 'Positive','Neutral',or 'Negative'. Query:{query}"
    )
    chain = prompt | llm
    sentiment = chain.invoke({"query": state['query']}).content
    return {"sentiment": sentiment}

def handle_technical(state: Query) -> Query:
    prompt = ChatPromptTemplate.from_template(
        "Provide a technical support response to the following query. Query:{query}"
    )
    chain = prompt | llm
    response = chain.invoke({"query": state['query']}).content
    return {"response": response}

def handle_billing(state: Query) -> Query:
    prompt = ChatPromptTemplate.from_template(
        "Provide a billing support response to the following query. Query:{query}"
    )
    chain = prompt | llm
    response = chain.invoke({"query": state['query']}).content
    return {"response": response}

def handle_general(state: Query) -> Query:
    prompt = ChatPromptTemplate.from_template(
        "Provide a general support response to the following query. Query:{query}"
    )
    chain = prompt | llm
    response = chain.invoke({"query": state['query']}).content
    return {"response": response}

def escalate(state: Query) -> Query:
    return {"response": "This query has been escalated to a human agent due to its negative sentiment"}

def route_query(state: Query) -> str:
    if state['sentiment'] == "Negative":
        return "escalate"
    elif state["category"] == "Technical":
        return "handle_technical"
    elif state["category"] == "Billing":
        return "handle_billing"
    else:
        return "handle_general"

# Setup LangGraph workflow
workflow = StateGraph(Query)
workflow.add_node("categorize", categorize)
workflow.add_node("analyze_sentiment", analyze_sentiment)
workflow.add_node("handle_technical", handle_technical)
workflow.add_node("handle_billing", handle_billing)
workflow.add_node("handle_general", handle_general)
workflow.add_node("escalate", escalate)

workflow.add_edge("categorize", "analyze_sentiment")
workflow.add_conditional_edges("analyze_sentiment", route_query, {
    "handle_technical": "handle_technical",
    "handle_billing": "handle_billing",
    "handle_general": "handle_general",
    "escalate": "escalate"
})

workflow.add_edge("handle_technical", END)
workflow.add_edge("handle_billing", END)
workflow.add_edge("handle_general", END)
workflow.add_edge("escalate", END)
workflow.set_entry_point("categorize")

app = workflow.compile()

# Function to run in Gradio
def run_customer_support(query: str) -> Dict[str, str]:
    results = app.invoke({"query": query})
    return {
        "Category": results.get("category"),
        "Sentiment": results.get("sentiment"),
        "Response": results.get("response")
    }

# Gradio Interface
iface = gr.Interface(
    fn=run_customer_support,
    inputs="text",
    outputs="json",
    title="AI Customer Support Agent",
    description="Ask me any query related to Technical, Billing, or General support."
)

if __name__ == "__main__":
    iface.launch()
