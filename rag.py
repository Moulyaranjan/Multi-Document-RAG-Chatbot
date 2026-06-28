from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import google.generativeai as genai

# Configure Gemini
from dotenv import load_dotenv
import os

load_dotenv()

GOOGLE_API_KEY = os.getenv(
    "GOOGLE_API_KEY"
)

genai.configure(
    api_key=GOOGLE_API_KEY
)

# Gemini Model
model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

print("Loading Embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings Loaded!")

print("Loading FAISS Database...")

db = FAISS.load_local(
    "faiss_db",
    embeddings,
    allow_dangerous_deserialization=True
)

print("RAG Chatbot Ready!")

while True:

    query = input("\nAsk Question (or type exit): ")

    if query.lower() == "exit":
        break
    st.write("DEBUG")
    st.write(repr(question))
    st.write(type(question))
    # Retrieve relevant chunks
    docs = db.similarity_search(
        query,
        k=5
    )

    for doc in docs:
     

     context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer is not present in the context, say:

"I could not find this information in the uploaded documents."

Context:
{context}

Question:
{query}

Answer:
"""

    response = model.generate_content(
        prompt
    )

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(response.text)

    print("\n" + "=" * 60)
    print("SOURCES")
    print("=" * 60)

    seen = set()

    for doc in docs:

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        citation = f"{source} | Page {page}"

        if citation not in seen:
            print(citation)
            seen.add(citation)