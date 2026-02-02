from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List, Dict, Any
import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Initialize Gemini LLM
# Reverting to 2.0-flash but limiting retries to avoid "too many requests" feeling
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", max_retries=1)
print(f"DEBUG: Initialized LLM with model: {llm.model}")

# Ensure parent directory is in path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from query_engine.query_engine import detect_query_intent, retrieve_relevant_clauses, load_vector_store

# Initialize vector store
STORE_NAME = "faiss_index" # Change this to "faiss1" to use the new index!
index, metadata = load_vector_store(name=STORE_NAME)

class ragstate(TypedDict):
    query: str
    intent: str
    retrieved_clauses: List[Dict[str, Any]]
    answer: str
    citations: List[Dict[str, Any]]

def intent_node(state: ragstate) -> ragstate:
    query = state["query"]
    intent = detect_query_intent(query)
    state["intent"] = intent
    return state

def retrieval_node(state: ragstate) -> ragstate:
    query = state["query"]
    # Retrieve relevant clauses using globally loaded index and metadata
    result = retrieve_relevant_clauses(query, index, metadata, k=3)
    state["retrieved_clauses"] = result
    return state

def answer_node(state: ragstate) -> ragstate:
    query = state["query"]
    retrieved_clauses = state.get("retrieved_clauses", [])
    
    if not retrieved_clauses:
        state["answer"] = "not specified in policy"
        state["citations"] = []
        return state
    
    # Prepare context for the LLM
    context = "\n\n".join([f"Clause {c['clause_number']} ({c['clause_title']}): {c['content']}" for c in retrieved_clauses])
    
    prompt = f"""You are a helpful insurance policy assistant. Answer the user's question based strictly on the provided policy clauses.
If the answer is not contained within the context below, respond exactly with "not specified in policy".

Context:
{context}

Question: {query}

Answer:"""

    # Generate answer using Gemini
    try:
        response = llm.invoke(prompt)
        state["answer"] = response.content
    except Exception as e:
        print(f"ERROR calling LLM: {e}")
        state["answer"] = f"Error generating answer: {str(e)}"
    
    # Collect citations
    citations = []
    for c in retrieved_clauses:
        citations.append({
            "clause_id": c["clause_number"],
            "page_no": c["page_number"]
        })
    state["citations"] = citations
    
    return state

# --- Build the Graph ---

workflow = StateGraph(ragstate)

# Add Nodes
workflow.add_node("detect_intent", intent_node)
workflow.add_node("retrieve_info", retrieval_node)
workflow.add_node("generate_answer", answer_node)

# Set up Edges
workflow.add_edge(START, "detect_intent")
workflow.add_edge("detect_intent", "retrieve_info")
workflow.add_edge("retrieve_info", "generate_answer")
workflow.add_edge("generate_answer", END)

# Compile Graph
graph = workflow.compile()

if __name__ == "__main__":
    # Test Question
    test_query = "What are the documents required for claim?"
    print(f"Running LangGraph for query: {test_query}")
    
    inputs = {"query": test_query}
    result = graph.invoke(inputs)
    
    print("\n--- Final Output ---")
    print(f"Intent: {result['intent']}")
    print(f"Answer: {result['answer']}")
    print(f"Citations: {result['citations']}")