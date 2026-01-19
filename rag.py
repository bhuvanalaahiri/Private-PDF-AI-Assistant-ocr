import uuid
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from db import collection

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def store_pdf_text(text, doc_id=None):
    if not doc_id:
        doc_id = str(uuid.uuid4())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    for chunk in chunks:
        vector = embedding_model.embed_query(chunk)
        collection.insert_one({
            "doc_id": doc_id,
            "text": chunk,
            "embedding": vector
        })

    return doc_id


def retrieve_context(query, top_k=4):
    query_vector = embedding_model.embed_query(query)

    docs = collection.find()
    scored = []

    for doc in docs:
        score = sum(a * b for a, b in zip(query_vector, doc["embedding"]))
        if score > 0.3:
            scored.append((score, doc["text"]))

    scored.sort(reverse=True)
    return "\n".join(text for _, text in scored[:top_k])
