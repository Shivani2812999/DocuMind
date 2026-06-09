import os
from dotenv import load_dotenv

# LangChain imports
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------

load_dotenv()

# --------------------------------------------------
# Check Gemini API Key
# --------------------------------------------------

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# --------------------------------------------------
# ChromaDB Directory
# --------------------------------------------------

persistence_directory = "chroma_db"

# --------------------------------------------------
# Load Embedding Model
# --------------------------------------------------

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# --------------------------------------------------
# Load Existing ChromaDB
# --------------------------------------------------

print("Loading ChromaDB...")

vectorstore = Chroma(
    persist_directory=persistence_directory,
    embedding_function=embeddings
)

# --------------------------------------------------
# Create Retriever
# --------------------------------------------------

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10
    }
)

# --------------------------------------------------
# User Query
# --------------------------------------------------

query = input("\nEnter your query: ")

# --------------------------------------------------
# Retrieve Relevant Documents
# --------------------------------------------------

print("\nSearching relevant documents...\n")

relevant_docs = retriever.invoke(query)

# --------------------------------------------------
# Check Results
# --------------------------------------------------

if not relevant_docs:
    print("No relevant documents found.")
    exit()

# --------------------------------------------------
# Print Retrieved Context
# --------------------------------------------------

print("=" * 80)
print("RETRIEVED DOCUMENTS")
print("=" * 80)

context_text = ""

for i, doc in enumerate(relevant_docs):

    source = doc.metadata.get("source", "Unknown")

    print(f"\nDocument {i + 1}")
    print(f"Source: {source}")

    print("\nContent:")
    print(doc.page_content)

    print("\n" + "-" * 80)

    # Build context for LLM
    context_text += doc.page_content + "\n"

# --------------------------------------------------
# Create Prompt
# --------------------------------------------------

combined_input = f"""
Answer the question ONLY using the retrieved context below.

If the answer is not found in the context,
reply exactly:
"I don't know."

Question:
{query}

Retrieved Context:
{context_text}
"""

# --------------------------------------------------
# Load Gemini Model
# --------------------------------------------------

print("\nLoading Gemini model...\n")

model = ChatGroq(
    model_name="llama-3.1-8b-instant",
    api_key=groq_api_key,
    temperature=0
)

# --------------------------------------------------
# Create Messages
# --------------------------------------------------

messages = [
    SystemMessage(
        content=(
            "You are a helpful AI assistant. "
            "Answer questions only from the retrieved context."
        )
    ),
    HumanMessage(content=combined_input)
]

# --------------------------------------------------
# Generate Response
# --------------------------------------------------

print("Generating response...\n")

result = model.invoke(messages)

# --------------------------------------------------
# Final Output
# --------------------------------------------------

print("=" * 80)
print("GENERATED RESPONSE")
print("=" * 80)

print(result.content)