import numpy as np
import os

# Load documents from knowledge base file
documents = []
knowledge_file = "data/medical_knowledge.txt"

if os.path.exists(knowledge_file):
    with open(
        knowledge_file,
        "r",
        encoding="utf-8"
    ) as file:
        documents = [
            line.strip()
            for line in file.readlines()
            if line.strip()
        ]
else:
    documents = [
        "High cholesterol increases the risk of heart disease.",
        "High blood pressure can damage arteries and increase cardiovascular risk.",
        "Regular exercise and healthy diet reduce cardiovascular complications.",
        "Elevated glucose levels may indicate diabetes risk."
    ]

semantic_model = None
semantic_index = None

if os.environ.get("ENABLE_SEMANTIC_RAG") == "1":
    try:
        import faiss
        from sentence_transformers import SentenceTransformer

        semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = semantic_model.encode(documents)
        semantic_index = faiss.IndexFlatL2(embeddings.shape[1])
        semantic_index.add(np.array(embeddings))
    except Exception:
        semantic_model = None
        semantic_index = None


def keyword_search(query):
    query_terms = set(query.lower().split())
    scored_documents = []

    for document in documents:
        document_terms = set(document.lower().replace(".", "").split())
        score = len(query_terms.intersection(document_terms))
        scored_documents.append((score, document))

    scored_documents.sort(reverse=True)
    return [document for score, document in scored_documents[:2] if score > 0]


def search_medical_knowledge(query):
    if semantic_model is None or semantic_index is None:
        results = keyword_search(query)
        return results or documents[:2]

    query_embedding = semantic_model.encode([query])

    distances, indices = semantic_index.search(
        np.array(query_embedding),
        k=2
    )

    results = []

    for idx in indices[0]:
        results.append(documents[idx])

    return results
