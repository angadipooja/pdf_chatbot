import os
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss

# Initialize the embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Function to extract text from PDF
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# Function to split text into chunks
def split_text_into_chunks(text, chunk_size=512):
    words = text.split()
    return [' '.join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

# Function to generate embeddings for each chunk
def generate_embeddings(chunks):
    return model.encode(chunks)

# Function to store embeddings in FAISS
def store_embeddings_in_faiss(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

# Main function to process PDF
def process_pdf(pdf_path):
    text = extract_text_from_pdf(pdf_path)
    chunks = split_text_into_chunks(text)
    embeddings = generate_embeddings(chunks)
    index = store_embeddings_in_faiss(embeddings)
    return index

if __name__ == "__main__":
    pdf_path = "negi2005.pdf"  # Replace with your PDF path
    index = process_pdf(pdf_path)
    print("PDF processed and embeddings stored in FAISS.")