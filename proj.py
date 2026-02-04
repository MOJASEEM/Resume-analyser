from google import genai
import chromadb
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
api_key = os.getenv("API_KEY")
client = genai.Client(api_key = api_key)

response = client.models.generate_content(
    model="gemini-1.5-flash",
    contents="take your own resume as the knowledge base and accurately respond to queries",
)

print(response.text)

def load_and_split_text(file_path, chunk_size=500):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Split text into manageable chunks
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    return chunks


# Load and split the book
document_path = "D:/CV/MOHAMMED JASEEM E K.pdf"
text_chunks = load_and_split_text(document_path)

# Initialize ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# Create or load a collection
collection = client.get_or_create_collection(name="knowledge_base")

# Add document chunks to the database
for i, chunk in enumerate(text_chunks):
    collection.add(documents=[chunk], ids=[str(i)])
print(f"Stored {len(text_chunks)} chunks in ChromaDB.")

def retrieve_documents(query, top_k=3):
    results = collection.query(query_texts=[query], n_results=top_k)
    return results["documents"][0] if results["documents"] else []

query = "What frameworks are you familiar with?"
retrieved_docs = retrieve_documents(query)
print("Relevant Sections:", retrieved_docs)
import google.generativeai as genai

# Configure Gemini API Key
genai.configure(api_key=api_key)
def generate_response(query, retrieved_docs):
    context = "\n".join(retrieved_docs)
    prompt = f"Context: Act as a resume expert and provide accurate answers based on the provided resume information.\n\nQuestion: {query}\n\nAnswer:"
    
    # Use GenerativeModel to generate text
    model = genai.GenerativeModel('models/gemini-1.5-flash')  # Choose the appropriate model
    response = model.generate_content(prompt)  
    
    # Extract the generated text
    return response.candidates[0].content.parts[0].text  # Extracting the generated answer
response = generate_response(query, retrieved_docs)
print("AI Response:", response)
