# 📘 TensorTutor: RAG-Powered Chatbot for GenAI Concepts

This project implements a **Retrieval-Augmented Generation (RAG)** chatbot to answer questions on **Generative AI concepts**.  
It uses **LangChain**, **ChromaDB**, **HuggingFace embeddings**, and **Gemini** as the LLM backend, with a fallback to **Mistral**.  
The chatbot is deployed via a **Gradio UI** for interactive use.

---

## 🚀 How Retrieval-Augmented Generation (RAG) Works

Think of RAG as a **research assistant + teacher** working together:  

1. **User asks a question**  
   Example: *"What is generative modeling?"*

2. **Retriever kicks in**  
   - The system looks up relevant chunks from a stored **knowledge base** (in this case, the GenAI textbook).  
   - This uses **vector search** (semantic similarity) instead of keyword matching.  

3. **Role of embeddings**  
   - Each chunk of text is converted into a vector (a list of numbers capturing meaning).  
   - The user’s query is also converted into a vector.  
   - The system finds the **closest vectors** → i.e., the most relevant textbook chunks.  

4. **LLM with context**  
   - Instead of asking Gemini alone, we provide:  
     - **The question**  
     - **The retrieved context chunks**  
   - Gemini then generates an answer grounded in that textbook context.  

🔎 **Dry Run Example**

- User input: *"Explain Naive Bayes as a generative model."*  
- Retriever finds chunks about Naive Bayes, conditional independence, P(x,y).  
- These chunks are given to Gemini.  
- Gemini produces:  
  *"Naive Bayes is a generative model because it learns the joint probability of features and classes…"*  

This ensures the answer is **relevant to the textbook**, not random internet knowledge.

---

## 🎯 When RAG is Helpful

RAG shines when:  
- ✅ **Domain-specific knowledge is required** (e.g., GenAI textbook, company policies, medical documents).  
- ✅ **LLM knowledge may be outdated** → RAG plugs in the latest data.  
- ✅ **Reducing hallucination risk** → LLM is guided by factual context.  
- ✅ **You need citations or traceability** → you can show exactly which chunk was used.  

---

## 🧠 When Pure LLM is Enough

You don’t always need RAG. A plain LLM works well when:  
- ✅ **General knowledge questions** (e.g., *“What is machine learning?”*).  
- ✅ **Creative tasks** (story writing, idea generation, brainstorming).  
- ✅ **Small-talk or open-domain conversation**.  
- ✅ **When latency matters** (RAG adds retrieval overhead).  

---

## ⚙️ Project Setup

### 1. Clone the repo
```bash
git clone https://github.com/monisharavi729735/TensorTutor.git
cd TensorTutor
```
### 2. Install dependencies
It’s recommended to create and activate a virtual environment before installing dependencies.

```bash
# Create a virtual environment (optional but recommended)
python3 -m venv env
source env/bin/activate   # On Linux/Mac
env\Scripts\activate      # On Windows
```

Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add environment variables
Create a .env file:

```bash
GOOGLE_API_KEY=your_google_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Add the textbook PDF

This project uses a textbook as the knowledge source for the RAG pipeline.  
Due to size limits, the PDF is **not included in the repository**.

Please download the file from Hugging Face and place it inside the `data/` folder:
https://huggingface.co/datasets/monishar729735/genai_textbook/tree/main

### 5. Ingest textbook into ChromaDB
```bash
python3 ingest_database.py
```

### 6. Run chatbot
```bash
python3 chatbot.py
```
A Gradio interface will open in your browser.

## 📊 Evaluation
Run the evaluation script to compare Gemini vs Gemini+RAG answers:

```bash
python3 evaluation.py
```
Results are stored in comparison.html for easy review.

## 📌 Key Takeaway
Pure LLMs = great generalists, but may hallucinate.

RAG-powered LLMs = grounded, domain-specific, more reliable.

This chatbot combines both for a balance of accuracy + creativity.
