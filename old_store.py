import os
import glob
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.helper import download_hugging_face_embeddings


load_dotenv()
PINECONE_API_KEY     = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX_NAME  = os.getenv("PINECONE_INDEX_NAME", "crops")
PINECONE_NAMESPACE   = os.getenv("PINECONE_NAMESPACE", "v1")


pc = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)
index = pc.Index(PINECONE_INDEX_NAME)

loader_kwargs = {}
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)


embedder = download_hugging_face_embeddings()


def ingest_pdfs(folder_path: str):
    """
    Load all PDFs in `folder_path`, split into chunks, embed and upsert to Pinecone.
    """
    # Gather PDF files
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    records = []

    for pdf_path in pdf_files:
        # Load pages
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        # Split into chunks
        chunks = splitter.split_documents(documents)

        # Prepare text list for batch embedding
        texts = [chunk.page_content for chunk in chunks]
        vectors = embedder.embed_documents(texts)

        # Create records with local chunk_index
        source_name = os.path.basename(pdf_path)
        local_counter = 0
        for chunk, vector in zip(chunks, vectors):
            local_counter += 1
            record_id = f"{source_name}_chunk{local_counter}"
            record = {
                "id": record_id,
                "values": vector,
                "metadata": {
                    "source_file": source_name,
                    "page": chunk.metadata.get("page", 0),
                    "chunk_index": local_counter,
                }
            }
            records.append(record)

    # Upsert in batches
    batch_size = 150
    total = len(records)
    for i in range(0, total, batch_size):
        batch = records[i : i + batch_size]
        index.upsert(vectors=batch, namespace=PINECONE_NAMESPACE)
        print(f"✅ Upserted batch {i // batch_size + 1} of {((total-1)//batch_size)+1}")

    print(f"🎉 Done! Total records upserted: {total}")


if __name__ == "__main__":
    ingest_pdfs("data")
