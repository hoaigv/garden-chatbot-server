import os
import json
from dotenv import load_dotenv
from pinecone import Pinecone

from src.helper import download_hugging_face_embeddings

# Load environment variables
dotenv_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path)

PINECONE_API_KEY      = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT  = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX_NAME   = os.getenv("PINECONE_INDEX_NAME", "crops")
PINECONE_NAMESPACE    = os.getenv("PINECONE_NAMESPACE", "v1")

# Initialize Pinecone client and index
pc    = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)
index = pc.Index(PINECONE_INDEX_NAME)

def load_jsonl_chunks(folder_path: str):
    """
    Đọc tất cả các file .jsonl trong folder_path,
    trả về list các dict (mỗi dict là một chunk đã pre-split).
    """
    chunks = []
    for fname in os.listdir(folder_path):
        if not fname.endswith(".jsonl"):
            continue
        full_path = os.path.join(folder_path, fname)
        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    obj["_source_file"] = fname
                    chunks.append(obj)
                except json.JSONDecodeError:
                    continue
    return chunks

def main():

    print("📄 Loading JSONL chunks...")
    jsonl_chunks = load_jsonl_chunks("data/tomato")
    texts = [obj.get("text", "") for obj in jsonl_chunks]

    # 2. Tính embedding cho batch
    print("🤖 Computing embeddings...")
    embedder = download_hugging_face_embeddings()
    embeddings = embedder.embed_documents(texts)  


    records = []
    for obj, vector in zip(jsonl_chunks, embeddings):
        record = {
            "id": obj.get("id"),
            "values": vector,              
            "metadata": {
                "text": obj.get("text", ""),  
                "url": obj.get("url"),
                "crawl_timestamp": obj.get("crawl_timestamp"),
                "chunk_index": obj.get("chunk_index"),
                "source_file": obj.get("_source_file"),
            }
        }
        records.append(record)

 
    print("📤 Upserting records to Pinecone...")
    batch_size = 150
    total = len(records)
    for i in range(0, total, batch_size):
        batch = records[i : i + batch_size]
        index.upsert(vectors=batch, namespace=PINECONE_NAMESPACE)
        print(f"✅ Upserted batch {i // batch_size + 1} of {((total-1)//batch_size)+1}")

    print("🎉 Done! Total records upserted:", total)

if __name__ == "__main__":
    main()
