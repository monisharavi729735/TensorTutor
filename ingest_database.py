from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from uuid import uuid4
from dotenv import load_dotenv
import os
import re

# Load environment variables from .env file
load_dotenv()

PDF_FILE_PATH = os.path.join("data", "genai_textbook.pdf")
CHROMA_PATH = "chroma_db"

# initialise embedding model
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# create a chroma vector db client to store and query embeddings
vector_store = Chroma(
    collection_name="genai_textbook_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH
)

loader = PyPDFLoader(PDF_FILE_PATH)
raw_documents = loader.load()

# split the doc into manageable chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=150,
    length_function=len,
    is_separator_regex=False
)

chunks = text_splitter.split_documents(raw_documents)

# Build aligned lists of texts, metadatas, and uuids
texts, metadatas, uuids = [], [], []
for doc in chunks:
    if doc.page_content and doc.page_content.strip():
        clean_text = re.sub(r'\s+', ' ', doc.page_content).strip()  # multiline chunk --> single line chunk
        texts.append(clean_text)
        metadatas.append(doc.metadata)  # store info related to each chunk
        uuids.append(str(uuid4()))  # assign a random unique id for each chunk
        
# Sanitize texts to avoid tokenizer crashes
sanitized_texts, sanitized_metadatas, sanitized_uuids = [], [], []
for t, m, u in zip(texts, metadatas, uuids):
    if not isinstance(t, str):
        print(f"Skipping non-string chunk: {type(t)}")
        continue
    clean_t = t.encode("utf-8", "ignore").decode("utf-8").strip()  # drop bad chars
    if clean_t:  # add non empty strings
        sanitized_texts.append(clean_t)
        sanitized_metadatas.append(m)
        sanitized_uuids.append(u)
    else:
        print("Skipping empty chunk")

texts, metadatas, uuids = sanitized_texts, sanitized_metadatas, sanitized_uuids

# Debugging checks
print(f"Chunks total: {len(chunks)} ")
print(f"Texts to embed: {len(texts)} | Metadatas: {len(metadatas)} | UUIDs: {len(uuids)}")

assert len(texts) == len(metadatas) == len(uuids), "Length mismatch!"
assert all(isinstance(t, str) for t in texts), "Non-string found in texts!"

# Quick test embed to catch errors early
try:
    _ = embeddings_model.embed_documents([texts[0]])
    print("First text embedded successfully")
except Exception as e:
    print("Embedding test failed:", e)
    raise

# Store in Chroma
vector_store.add_texts(
    texts=texts,
    metadatas=metadatas,
    ids=uuids
)

print(f"Processed and stored {len(texts)} chunks from the PDF.")
