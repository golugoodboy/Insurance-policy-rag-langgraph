import faiss
import os
import json

def get_paths(name="faiss_index"):
    base_dir = "rag_antigravity/vector_store"
    index_path = os.path.join(base_dir, f"{name}.index")
    meta_path = os.path.join(base_dir, f"metadata_{name}.json")
    return index_path, meta_path

def save_faiss_index(index, name="faiss_index"):
    path, _ = get_paths(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)
    print(f"Index saved to {path}")

def save_metadata(text, metadata, name="faiss_index"):
    _, path = get_paths(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"text": text, "metadata": metadata}, f, ensure_ascii=False, indent=2)
    print(f"Metadata saved to {path}")

def load_faiss_index(name="faiss_index"):
    path, _ = get_paths(name)
    return faiss.read_index(path)

def load_metadata(name="faiss_index"):
    _, path = get_paths(name)
    with open(path, "r") as f:
        return json.load(f)




