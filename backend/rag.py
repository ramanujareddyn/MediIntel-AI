from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "High cholesterol increases the risk of heart disease.",
    "High blood pressure can damage arteries and increase cardiovascular risk.",
    "Regular exercise and healthy diet reduce cardiovascular complications.",
    "Elevated glucose levels may indicate diabetes risk."
]

embeddings = model.encode(documents)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))


def search_medical_knowledge(query):

    query_embedding = model.encode([query])

    distances, indices = index.search(
        np.array(query_embedding),
        k=2
    )

    results = []

    for idx in indices[0]:
        results.append(documents[idx])

    return results