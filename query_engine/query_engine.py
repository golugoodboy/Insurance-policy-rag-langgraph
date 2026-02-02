import faiss
import numpy as np
import sys
import os
from sentence_transformers import SentenceTransformer

# Add parent directory to path so we can import vector_store
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_store.faiss_store import load_faiss_index, load_metadata

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def load_vector_store(name="faiss_index"):
    index = load_faiss_index(name=name)
    metadata = load_metadata(name=name)
    return index, metadata

def detect_query_intent(query : str) ->str:
    intent_keywords = {
        "coverage": ["coverage", "what is covered", "does it cover", "covered under", "covered for"],
        "waiting_period": ["waiting period", "how long", "when does it start", "after how long"],
        "exclusion": ["exclusion", "not covered", "what is not covered", "not covered under", "not covered for"],
        "eligibility": ["eligibility", "who can apply", "am i eligible", "eligible for"],
        "claim_process": ["claim process", "how to claim", "claim procedure", "how to file a claim"],
        "documents": ["documents required", "what documents", "documents needed", "documents to submit"],
        "other": []
    }

    query_lower = query.lower()

    for intent, keywords in intent_keywords.items():
        for keyword in keywords:
            if keyword in query_lower:
                return intent
    
    return "other"


def retrieve_relevant_clauses(query : str, index, metadata, k : int = 3):
    query_embedding = embedding_model.encode([query]).astype("float32")
    distances, indices = index.search(query_embedding, k)
    
    relevant_clauses = []
    for i, idx in enumerate(indices[0]):
        relevant_clauses.append(metadata["metadata"][idx])
    
    return relevant_clauses


def generate_response(query : str, relevant_clauses : list) -> str:
    context = "\n\n".join([f"Clause {c['clause_number']} ({c['clause_title']}): {c['content']}" for c in relevant_clauses])
    prompt = f"""Based on the following policy clauses, answer the user's question. 
If the information is not present in the clauses below, strictly respond with "not specified in policy".

Context:
{context}

Question: {query}

Answer:"""
    return prompt

if __name__ == "__main__":
    # 1. Load the database
    print("Loading vector store...")
    index, metadata = load_vector_store()
    
    # 2. Set a test question
    user_query = "What are the documents required for claim?"
    
    print(f"\n[USER]: {user_query}")
    
    # 3. Step-by-Step Flow
    intent = detect_query_intent(user_query)
    print(f"[INTENT]: {intent}")
    
    matching_clauses = retrieve_relevant_clauses(user_query, index, metadata)
    print(f"[RETRIEVED]: Found {len(matching_clauses)} relevant clauses.")
    
    final_prompt = generate_response(user_query, matching_clauses)
    
    print("\n" + "="*50)
    print("FINAL PROMPT PREPARED FOR AI:")
    print("="*50)
    print(final_prompt)
