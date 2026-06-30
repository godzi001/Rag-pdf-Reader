from sentence_transformers import SentenceTransformer

# Load the model only once
model = SentenceTransformer("all-MiniLM-L6-v2")

def create_embeddings(chunks):
    """
    Converts a list of text chunks into embeddings.
    """
    return model.encode(chunks)