# evaluation.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os
import re

# Load env
load_dotenv()

# Config
CHROMA_PATH = "chroma_db"
google_api_key = os.environ.get("GOOGLE_API_KEY")
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found in environment variables.")

# Embeddings + Vector DB
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = Chroma(
    collection_name="genai_textbook_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,
)
retriever = vector_store.as_retriever(search_kwargs={'k': 5})

# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0,
    google_api_key=google_api_key
)

# Evaluation questions
questions = [
    "What is generative modeling?",
    "How does Naive Bayes work as a generative model?",
    "What is the difference between generative and discriminative models?",
    "Why might generative models fail with complex data?",
    "Explain the idea of latent variables in generative models."
]

def ask_gemini(question: str) -> str:
    """Ask Gemini directly without RAG."""
    response = llm.invoke(question)
    return response.content.strip()

def ask_rag(question: str) -> str:
    """Ask Gemini with RAG context from Chroma."""
    docs = retriever.invoke(question)
    knowledge = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
    You are TensorTutor, an AI tutor.
    Answer clearly and confidently using the following context:

    Context:
    {knowledge}

    Question: {question}
    """
    response = llm.invoke(prompt)
    return response.content.strip()

def get_available_filename(base_name="comparison", ext="html"):
    """Return a unique filename by appending numbers if file exists."""
    filename = f"{base_name}.{ext}"
    counter = 1
    while os.path.exists(filename):
        filename = f"{base_name}_{counter}.{ext}"
        counter += 1
    return filename

if __name__ == "__main__":
    print("Running evaluation...\n")

    filename = get_available_filename()
    with open(filename, "w", encoding="utf-8") as f:
        # Write jtml boilerplate
        f.write("<html><head><meta charset='utf-8'><title>Comparison</title></head><body>")
        f.write("<h1>Model Comparison</h1>")

        for q in questions:
            f.write(f"<h2>Question: {q}</h2>")

            ans_gemini = ask_gemini(q)
            ans_rag = ask_rag(q)

            # convert **bold** and * bullets into html
            def format_answer(text):
                text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
                
                text = re.sub(r"^\* (.*)", r"<li>\1</li>", text, flags=re.MULTILINE)
                
                if "<li>" in text:
                    text = "<ul>\n" + text + "\n</ul>"
                    
                text = text.replace("\n", "<br>\n") # formatting for newline
                return text

            f.write("<h3>Gemini-only answer:</h3>")
            f.write(f"<p>{format_answer(ans_gemini)}</p>")

            f.write("<h3>Gemini+RAG answer:</h3>")
            f.write(f"<p>{format_answer(ans_rag)}</p>")

            f.write("<hr>")

        f.write("</body></html>")

    print(f"Results saved to {filename}")