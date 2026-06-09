from dotenv import load_dotenv

from langchain_chroma import Chroma

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_groq import ChatGroq

load_dotenv()

# =====================================================
# CONFIG
# =====================================================

PERSIST_DIRECTORY = "chroma_db"

# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# =====================================================
# LOAD VECTOR DATABASE
# =====================================================

print("Loading ChromaDB...")

vectorstore = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embeddings
)

# =====================================================
# CREATE RETRIEVER
# =====================================================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10
    }
)

# =====================================================
# LOAD GROQ MODEL
# =====================================================

print("Loading LLM...")

model = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0.2,
    max_tokens=2048
)

# =====================================================
# CHAT HISTORY MEMORY
# =====================================================

chat_history = []

# =====================================================
# GENERATE RESPONSE
# =====================================================

def generate_response(query):

    print("\nSearching relevant documents...")

    # -------------------------------------------------
    # RETRIEVE DOCUMENTS
    # -------------------------------------------------

    relevant_docs = retriever.invoke(query)

    # -------------------------------------------------
    # DISPLAY RETRIEVED DOCUMENTS
    # -------------------------------------------------

    print("\n" + "=" * 80)
    print("RETRIEVED DOCUMENTS")
    print("=" * 80)

    context_text = ""

    for i, doc in enumerate(relevant_docs):

        print(f"\nDocument {i + 1}")
        print(f"Source: {doc.metadata['source']}\n")
        print(f"Content:\n{doc.page_content}")

        print("\n" + "-" * 80)

        context_text += doc.page_content + "\n"

    # -------------------------------------------------
    # CHAT HISTORY
    # -------------------------------------------------

    history_text = ""

    for msg in chat_history[-6:]:

        history_text += f"{msg['role']}: {msg['content']}\n"

    # -------------------------------------------------
    # PROMPT
    # -------------------------------------------------

    combined_input = f"""
You are a conversational AI assistant.

Use BOTH:
1. Chat history
2. Retrieved context

to answer the question.

RULES:
- Answer ONLY from retrieved context.
- Use chat history for understanding follow-up questions.
- If answer is not found, say:
  "I don't know."

CHAT HISTORY:
{history_text}

CURRENT QUESTION:
{query}

RETRIEVED CONTEXT:
{context_text}
"""

    messages = [
        SystemMessage(
            content="You are a helpful conversational RAG assistant."
        ),
        HumanMessage(content=combined_input)
    ]

    # -------------------------------------------------
    # GENERATE RESPONSE
    # -------------------------------------------------

    print("\nGenerating response...")

    result = model.invoke(messages)

    # -------------------------------------------------
    # STORE MEMORY
    # -------------------------------------------------

    chat_history.append({
        "role": "user",
        "content": query
    })

    chat_history.append({
        "role": "assistant",
        "content": result.content
    })

    return result.content

# =====================================================
# MAIN CHAT LOOP
# =====================================================

print("\n" + "=" * 80)
print("CONVERSATIONAL RAG ASSISTANT")
print("Type 'exit' to quit")
print("=" * 80)

while True:

    # -------------------------------------------------
    # USER INPUT
    # -------------------------------------------------

    query = input("\nYou: ")

    # -------------------------------------------------
    # EXIT
    # -------------------------------------------------

    if query.lower() in ["exit", "quit", "bye"]:
        print("\nGoodbye!")
        break

    # -------------------------------------------------
    # GENERATE ANSWER
    # -------------------------------------------------

    response = generate_response(query)

    # -------------------------------------------------
    # DISPLAY RESPONSE
    # -------------------------------------------------

    print("\n" + "=" * 80)
    print("ASSISTANT RESPONSE")
    print("=" * 80)

    print(response)

    print("\n" + "=" * 80)