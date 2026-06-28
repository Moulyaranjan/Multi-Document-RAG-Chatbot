import streamlit as st
import os
import pandas as pd
import google.generativeai as genai
import whisper

import time

from PIL import Image
import pytesseract
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader
)

from langchain_core.documents import Document

from streamlit_mic_recorder import mic_recorder

from gtts import gTTS

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Spacer
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv(
   "GOOGLE_API_KEY"
)

genai.configure(
    api_key=GOOGLE_API_KEY
)


# ==================================================
# CONFIG
# ==================================================

genai.configure(api_key=GOOGLE_API_KEY)

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

os.makedirs("uploaded_docs", exist_ok=True)

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Multi-Document RAG Assistant",
    page_icon="📚",
    layout="wide"
)

# ==================================================
# CSS
# ==================================================

st.markdown("""
<style>

.main{
    background:#0B1020;
}

.block-container{
    padding-top:1rem;
    max-width:1100px;
}

[data-testid="stSidebar"]{
    background:#111827;
}

[data-testid="stSidebar"] *{
    color:white;
}

.hero{
    max-width: 900px;
    margin: 0 auto 30px auto;

    padding: 35px 40px;

    border-radius: 28px;

    background: linear-gradient(
        135deg,
        #16213E,
        #1F1C4D
    );

    box-shadow:
        0 10px 30px rgba(0,0,0,0.3);

    text-align: center;
}

.hero-title{
    font-size:3rem;
    font-weight:700;
    line-height: 1.2;
}

.hero-sub{
    margin-top: 15px;
    font-size: 1.1rem;
    color: #B8C0D0;
}

.chat-card{
    background:rgba(255,255,255,0.05);
    backdrop-filter:blur(20px);

    border-radius:20px;

    padding:15px;

    border:1px solid rgba(255,255,255,0.08);
}

.stChatMessage{
    background:rgba(255,255,255,0.03);

    border-radius:20px;

    padding:10px;

    margin-bottom:10px;
}

.stChatInput{
    position:sticky;
    bottom:0;
}

.metric-card{
    text-align:center;

    padding:18px;

    border-radius:18px;
            
    min-height:90px;

    background:rgba(255,255,255,0.05);
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pages" not in st.session_state:
    st.session_state.pages = 0

if "chunks" not in st.session_state:
    st.session_state.chunks = 0

if "db" not in st.session_state:
    st.session_state.db = None

# ==================================================
# EMBEDDINGS
# ==================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==================================================
# LOAD EXISTING DB
# ==================================================

@st.cache_resource
def load_db():

    try:
        return FAISS.load_local(
            "faiss_db",
            embeddings,
            allow_dangerous_deserialization=True
        )

    except:
        return None

if st.session_state.db is None:
    st.session_state.db = load_db()

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("📚 Documents")

    uploaded_files = st.file_uploader(
        "Upload Files",
        type=[
            "pdf",
            "docx",
            "pptx",
            "txt",
            "csv",
            "xlsx",
            "png",
            "jpg",
            "jpeg"
            "md"
        ],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.markdown("### Uploaded Files")

        for file in uploaded_files:

            st.markdown(
                f"""
                <div style="
                padding:10px;
                background:#1F2937;
                border-radius:10px;
                margin-bottom:8px;
                ">
                📄 {file.name}
                </div>
                """,
                unsafe_allow_html=True
            )

    process_btn = st.button(
        "⚡ Process Documents",
        use_container_width=True
    )

    new_chat_btn = st.button(
        "➕ New Chat",
        use_container_width=True
    )

    clear_btn = st.button(
        "🗑 Clear Chat",
        use_container_width=True
    )

    if new_chat_btn:

        st.session_state.messages = []
        st.rerun()

    if clear_btn:

        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.metric(
        "Documents",
        len(uploaded_files) if uploaded_files else 0
    )

    st.metric(
        "Pages",
        st.session_state.pages
    )

    st.metric(
        "Chunks",
        st.session_state.chunks
    )

    with st.sidebar:

     with st.expander("Voice Debug"):

        st.write(
            "Voice file:",
            os.path.exists("voice.wav")
        )

        if os.path.exists("voice.wav"):

            st.write(
                os.path.getsize("voice.wav")
            )

    chat_text = "\n\n".join(
     [
        f"{m['role']}:\n{m['content']}"
        for m in st.session_state.messages
     ]
 )


    if "notes" in st.session_state:

     st.download_button(
        "⬇ Download Notes",
        st.session_state["notes"],
        file_name="study_notes.txt",
        mime="text/plain",
        use_container_width=True
    )
     
    if "quiz" in st.session_state:

     st.download_button(
        "⬇ Download Quiz",
        st.session_state["quiz"],
        file_name="quiz.txt",
        mime="text/plain",
        use_container_width=True
    )
     

     chat_text = "\n\n".join(
    [
        f"{m['role']}:\n{m['content']}"
        for m in st.session_state.messages
    ]
    )

    st.download_button(
    "⬇ Export Chat",
    chat_text,
    file_name="chat_history.txt",
    mime="text/plain"
   )

    if st.button("📄 Export Chat PDF"):

      pdf_file = "chat_history.pdf"

      doc = SimpleDocTemplate(
        pdf_file
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "RAG Assistant Chat Export",
            styles["Title"]
        )
    )

    content.append(
        Spacer(1, 20)
    )

    for msg in st.session_state.messages:

        role = msg["role"].upper()

        content.append(
            Paragraph(
                f"<b>{role}</b>",
                styles["Heading3"]
            )
        )

        content.append(
            Paragraph(
                msg["content"].replace(
                    "\n",
                    "<br/>"
                ),
                styles["BodyText"]
            )
        )

        content.append(
            Spacer(1, 12)
        )

        doc.build(content)

        with open(
        pdf_file,
        "rb"
    ) as f:

         st.download_button(
            "⬇ Download Chat PDF",
            f,
            file_name="chat_history.pdf",
            mime="application/pdf"
        )
# ==================================================
# PROCESS DOCUMENTS
# ==================================================

if process_btn and uploaded_files:

    with st.spinner("Processing documents..."):

        documents = []

        for file in uploaded_files:

            save_path = os.path.join(
                "uploaded_docs",
                file.name
            )

            with open(save_path, "wb") as f:
                f.write(file.getbuffer())

            ext = file.name.split(".")[-1].lower()

        try:

                if ext == "pdf":

                    loader = PyPDFLoader(save_path)
                    documents.extend(loader.load())

                elif ext == "docx":

                    loader = UnstructuredWordDocumentLoader(save_path)
                    documents.extend(loader.load())

                elif ext == "pptx":

                    loader = UnstructuredPowerPointLoader(save_path)
                    documents.extend(loader.load())

                elif ext == "txt":

                    loader = TextLoader(save_path)
                    documents.extend(loader.load())

                elif ext == "csv":

                    loader = CSVLoader(save_path)
                    documents.extend(loader.load())

                elif ext == "md":

                 loader = TextLoader(save_path)
                 documents.extend(loader.load())

                elif ext == "png" or ext == "jpg" or ext == "jpeg":

                  image = Image.open(save_path)

                  text = pytesseract.image_to_string(
                       image
                )

                  documents.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": file.name
                                }
                            )
                        )

                elif ext == "xlsx":

                        df = pd.read_excel(
                            save_path
                        )

                        documents.append(
                            Document(
                                page_content=df.to_string(),
                                metadata={
                                    "source": file.name
                                }
                            )
                        )

        except Exception as e:

                        st.error(
                            f"Error reading {file.name}: {e}"
                        )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(
            documents
        )

        if len(chunks) == 0:

            st.error(
                "No text extracted from documents."
            )

            st.stop()

        db = FAISS.from_documents(
            chunks,
            embeddings
        )

        db.save_local("faiss_db")

        st.cache_resource.clear()

        st.session_state.db = db
        st.session_state.pages = len(documents)
        st.session_state.chunks = len(chunks)

        st.success(
            "Knowledge Base Updated Successfully!"
        )

# ==================================================
# MAIN UI
# ==================================================

st.markdown("""
<div class="hero">

<div class="hero-title">
🚀 RAG Assistant
</div>

<div class="hero-sub">
Chat with PDFs • PPTs • DOCX • CSV • Excel Files
</div>

</div>
""", unsafe_allow_html=True)

c1,c2,c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="metric-card">
    📄<br><br>
    Documents Loaded
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
    🤖<br><br>
    Gemini AI
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric-card">
    ⚡<br><br>
    Semantic Search
    </div>
    """, unsafe_allow_html=True)


if len(st.session_state.messages)==0:

    st.markdown("""
    ### 👋 Welcome

    Upload documents on the left sidebar and ask:

    - Summarize this document
    - Explain this topic
    - Generate quiz questions
    - Create study notes
    """)

    col1, col2 = st.columns(2)

    with col1:

     generate_notes = st.button(
        "📚 Generate Notes"
    )

    with col2:

     generate_quiz = st.button(
        "🧠 Generate Quiz"
    )

# ==================================================
# CHAT HISTORY
# ==================================================

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ==================================================
# CHAT INPUT
# ==================================================
# ==================================================
# CHAT INPUT + VOICE INPUT
# ==================================================

col1, col2 = st.columns([12, 1])

with col1:
    text_question = st.chat_input(
        "Ask a question..."
    )

with col2:
    audio = mic_recorder(
        start_prompt="🎤",
        stop_prompt="⏹",
        just_once=False
    )

voice_question = None

if audio:

    with open("voice.wav", "wb") as f:
        f.write(audio["bytes"])

    whisper_model = whisper.load_model("base")

    result = whisper_model.transcribe(
        os.path.abspath("voice.wav")
    )

    voice_question = result["text"]
    with st.chat_message("user"):
      st.markdown(f"🎤 {voice_question}")

question = None

if voice_question:
    question = voice_question

elif text_question:
    question = text_question

db = st.session_state.db

if generate_notes and db:

    docs = db.similarity_search(
        "important concepts",
        k=10
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    response = model.generate_content(
        f"""
Create structured study notes.

Context:
{context}

Include:
1. Key Concepts
2. Definitions
3. Important Points
4. Exam Tips
"""
    )
    st.session_state["quiz"] = response.text

    pdf_file = "quiz.pdf"

    doc = SimpleDocTemplate(pdf_file)

    styles = getSampleStyleSheet()

    content = [
        Paragraph(
    st.session_state["quiz"].replace(
        "\n",
        "<br/>"
    ),
    styles["BodyText"]
)
    ]

    doc.build(content)

    st.session_state["notes"] = response.text

    pdf_file = "study_notes.pdf"

    doc = SimpleDocTemplate(pdf_file)

    styles = getSampleStyleSheet()

    content = [
       Paragraph(
    st.session_state["notes"].replace(
        "\n",
        "<br/>"
    ),
    styles["BodyText"]
) 
    ]

    doc.build(content)
    st.markdown("## 📚 Notes")

    st.markdown(response.text)

    with open(
    "study_notes.pdf",
    "rb"
) as pdf:

     st.download_button(
        "⬇ Download Notes PDF",
        pdf,
        file_name="study_notes.pdf",
        mime="application/pdf"
    )

if generate_quiz and db:

     docs = db.similarity_search(
        "important concepts",
        k=10
    )

     context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

     response = model.generate_content(
        f"""
Generate 10 MCQs.

Context:
{context}

Provide answers at the end.
"""
    )

     st.markdown("## 🧠 Quiz")

     st.markdown(response.text)

     with open(
    "quiz.pdf",
    "rb"
) as pdf:

      st.download_button(
        "⬇ Download Quiz PDF",
        pdf,
        file_name="quiz.pdf",
        mime="application/pdf"
    )

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        if st.session_state.db is None:

            answer = (
                "Please upload documents and "
                "click Process Documents first."
            )

            st.warning(answer)

        else:

            with st.spinner(
                "Searching documents..."
            ):

             docs = st.session_state.db.similarity_search(
                    question,
                    k=5
                )

             context = "\n\n".join(
                    [
                        doc.page_content
                        for doc in docs
                    ]
                )

        history = "\n".join(
     [
        f"{m['role']}: {m['content']}"
        for m in st.session_state.messages[-6:]
     ]
    )

        prompt = f"""
     You are a helpful assistant.

     Conversation History:
     {history}

     Context:
     {context}

     Question:
     {question}

     Answer:
     """

    try:

        response = model.generate_content(
                            prompt
        )

        answer = response.text

        from gtts import gTTS

        tts = gTTS(
          text=answer,
          lang="en"
        )

        tts.save(
          "answer.mp3"
        )

        st.audio(
          "answer.mp3"
        )

    except Exception as e:

            answer = f"Error: {str(e)}"

    placeholder = st.empty()

    full_text = ""

    for word in answer.split():

      full_text += word + " "

      placeholder.markdown(
        full_text
    )

    time.sleep(0.03)

    with st.expander("📖 Sources"):

                shown = set()

                for doc in docs:

                            source = os.path.basename(
                                doc.metadata.get(
                                    "source",
                                    "Unknown"
                                )
                            )

                            page = doc.metadata.get(
                                "page",
                                "N/A"
                            )

                            citation = (
                                f"{source} | Page {page}"
                            )

                            if citation not in shown:

                             st.markdown(
                             f"### 📄 {citation}"
                             )

                            st.info(
                            doc.page_content[:500]
                             )

                            shown.add(citation)

    st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "Powered by Gemini • LangChain • FAISS • Streamlit"
)


