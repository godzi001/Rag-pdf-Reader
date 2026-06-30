from pdf_reader import extract_text_from_pdf
from chunker import chunk_text
from embeddings import create_embeddings
from vector_store import VectorStore
from llm import ask_llm

# Load PDF
pdf_path = "documentss/ai.pdf"

text = extract_text_from_pdf(pdf_path)

# Split into chunks
chunks = chunk_text(text)

# Create embeddings
embeddings = create_embeddings(chunks)

# Create vector database
vector_db = VectorStore(embeddings)

print("=" * 60)
print("📚 RAG Chatbot Ready!")
print("Type 'exit' to quit.")
print("=" * 60)

while True:

    question = input("\nAsk a question: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    # Convert question into embedding
    question_embedding = create_embeddings([question])[0]

    # Retrieve relevant chunks
    indices = vector_db.search(question_embedding)

    # Build context
    context = ""

    print("\nRetrieved Chunks:\n")

    for idx in indices:
        print("=" * 60)
        print(chunks[idx])
        context += chunks[idx] + "\n\n"

    print("\nGenerating answer...\n")

    # Ask Gemini
    answer = ask_llm(question, context)

    print("=" * 60)
    print("Answer:\n")
    print(answer)
    print("=" * 60)