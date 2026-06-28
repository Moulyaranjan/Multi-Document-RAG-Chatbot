import os
from langchain_community.document_loaders import PyPDFLoader

documents = []

pdf_folder = "data"

for file in os.listdir(pdf_folder):

    print("Found:", file)

    if file.lower().endswith(".pdf"):

        pdf_path = os.path.join(
            pdf_folder,
            file
        )

        print("Loading PDF:", pdf_path)

        loader = PyPDFLoader(pdf_path)

        documents.extend(
            loader.load()
        )

print("Total Pages:", len(documents))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

print("Splitting Documents...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(
    documents
)

print("Total Chunks:", len(chunks))

print("Loading Embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Creating FAISS Database...")

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local("faiss_db")

print("✅ FAISS Database Created Successfully!")