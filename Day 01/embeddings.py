from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

text = "Eiffel Tower is in Paris and is a famous landmark, it is 324 meters tall"

embedding = model.encode(text)

print("Vector Embeddings", embedding)
