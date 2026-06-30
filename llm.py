import google.generativeai as genai
from config import GEMINI_API_KEY

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")


def ask_llm(question, context):

    prompt = f"""
You are an assistant.

Answer ONLY using the provided context.

Context:

{context}

Question:

{question}
"""

    response = model.generate_content(prompt)

    return response.text