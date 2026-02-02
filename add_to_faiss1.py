from insertion_pipeline import run_insertion_pipeline
import os

# 1. Path to your PDF file
pdf_path = r"C:\Users\Goludev\Desktop\langchain\rag_antigravity\health_policy_dummy.pdf"

# 2. Name for your second index
new_index_name = "faiss1"

# 3. Run the pipeline
# This will create:
# - rag_antigravity/vector_store/faiss1.index
# - rag_antigravity/vector_store/metadata_faiss1.json
run_insertion_pipeline(pdf_path, index_name=new_index_name)

print("\nTo use this new index in your workflow, update STORE_NAME in workflow_graph.py to 'faiss1'")
