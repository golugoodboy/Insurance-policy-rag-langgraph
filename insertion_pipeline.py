import pdfplumber
import re
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from vector_store.faiss_store import save_faiss_index, save_metadata

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

######################Ingestion Pipelines ######################################
def extract_text_from_pdf(pdf_path):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages.append({"page_number": i + 1, "text": text})
    return pages


SECTION_PATTERNS = {
    "Definitions": r".*DEFINITIONS",
    "Coverage": r".*(COVERAGE|BENEFITS|BASE COVERS)",
    "Waiting Periods": r".*WAITING PERIOD",
    "Exclusions": r".*EXCLUSIONS",
    "Claim Procedure": r".*CLAIM PROCEDURE",
    "Documents Required": r".*DOCUMENTS REQUIRED",
    "General Terms": r".*GENERAL TERMS"
}

def detect_section(pages):
    section_map = []
    current_section = "Unknown"

    for page in pages:
        for line in page["text"].split("\n"):
            clean_line = line.strip().upper()
            is_header = False

            # Check if this line is a section header
            for section_name, pattern in SECTION_PATTERNS.items():
                if re.match(pattern, clean_line):
                    current_section = section_name
                    is_header = True
                    break
            
            # Store the mapping
            section_map.append({
                "page_number": page["page_number"],
                "section": current_section,
                "original_line": line,
                "is_header": is_header
            })
    return section_map

CLAUSE_REGEX = r"^(\d+(\.\d+)*\.?)\s+(.+)"

def extract_clauses(section_map):
    clauses = []
    current_clause_text = None

    for item in section_map:
        line = item["original_line"].strip()
        
        # If it's a section header, finish the current clause and skip
        if item["is_header"]:
            if current_clause_text:
                clauses.append(current_clause_text)
                current_clause_text = None
            continue

        match = re.match(CLAUSE_REGEX, line)

        if match:
            if current_clause_text:
                clauses.append(current_clause_text)
            
            current_clause_text = {
                "clause_number": match.group(1),
                "clause_title": match.group(3),
                "content": "",
                "page_number": item["page_number"],
                "section": item["section"]
            }
        elif current_clause_text:
            # Don't append empty lines
            if line:
                current_clause_text["content"] += " " + line
    
    if current_clause_text:
        clauses.append(current_clause_text)
    
    return clauses  
            
def classify_coverage_type(section_name):
    mapping = {
        "Coverage": "coverage",
        "Waiting Periods": "waiting_period",
        "Exclusions": "exclusion",
        "Eligibility": "eligibility",
        "Claim Procedure": "claim_process",
        "Documents Required": "documents"
    }
    return mapping.get(section_name, "other")

def enrich_clauses(clauses):
    for clause in clauses:
        clause["coverage_type"] = classify_coverage_type(clause["section"])
    return clauses

class PolicyClause(BaseModel):
    clause_number: str
    clause_title: str
    section: str
    coverage_type: str
    content: str
    page_number: int

def validate_clauses(clauses):
    return [PolicyClause(**c).model_dump() for c in clauses]

def run_insertion_pipeline(pdf_path, index_name="faiss_index"):
    print(f"Starting ingestion for: {pdf_path}")
    
    # 1. Extract
    pages = extract_text_from_pdf(pdf_path)
    
    # 2. Section mapping
    section_map = detect_section(pages)
    
    # 3. Clause extraction
    clauses = extract_clauses(section_map)
    
    # 4. Enrichment
    enriched_clauses = enrich_clauses(clauses)
    
    # 5. Validation
    validated_clauses = validate_clauses(enriched_clauses)

    # 6. Embeddings
    texts_to_embed = [f"{c['clause_title']}: {c['content']}" for c in validated_clauses]
    print(f"Generating embeddings for {len(texts_to_embed)} clauses...")
    embeddings = embedding_model.encode(texts_to_embed)
    embeddings = np.array(embeddings).astype("float32")

    # 7. Indexing
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # 8. Save
    save_faiss_index(index, name=index_name)
    save_metadata(texts_to_embed, validated_clauses, name=index_name)
    
    print(f"Successfully saved to index '{index_name}'!")

if __name__ == "__main__":
    # Default execution
    dummy_pdf = r"C:\Users\Goludev\Desktop\langchain\rag_antigravity\health_policy_dummy.pdf"
    
    # You can change these to create another index!
    # Example: run_insertion_pipeline(dummy_pdf, index_name="faiss1")
    
    run_insertion_pipeline(dummy_pdf, index_name="faiss_index")














