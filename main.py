from pdf_reader import extract_text_from_pdf
from chunker import chunk_text
from embeddings import create_embeddings
from vector_store import VectorStore
from llm import ask_llm

# ==========================
# SETTINGS
# ==========================
DEBUG = False  # True = show retrieved chunks

import os

pdf_name = input("Enter PDF filename (example: resume.pdf): ")
pdf_path = os.path.join("documentss", pdf_name)

# ==========================
# LOAD PDF
# ==========================
print("Loading PDF...")

text = extract_text_from_pdf(pdf_path)

chunks = chunk_text(text)

embeddings = create_embeddings(chunks)

vector_db = VectorStore(embeddings)

print("\n" + "=" * 60)
print("📚 RAG PDF Chatbot Ready!")
print("Type 'exit' to quit.")
print("=" * 60)

# ==========================
# CHAT LOOP
# ==========================
while True:

    question = input("\nAsk a question: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    try:
        # Create embedding for question
        question_embedding = create_embeddings([question])[0]

        # Search similar chunks
        indices = vector_db.search(question_embedding)

        context = ""

        if DEBUG:
            print("\nRetrieved Chunks:\n")

        for idx in indices:

            if DEBUG:
                print("=" * 60)
                print(chunks[idx])

            context += chunks[idx] + "\n\n"

        if DEBUG:
            print("\nGenerating answer...\n")

        # Ask Gemini
        answer = ask_llm(question, context)

        print("\n" + "=" * 60)
        print("Answer:\n")
        print(answer)
        print("=" * 60)

    except Exception as e:
        print("\nAn error occurred:")
        print(e)