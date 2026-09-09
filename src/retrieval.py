"""
Projet 4 (partie 1/2) — RAG avec LangChain : chunking + retrieval hybride.

Objectif : refaire, avec LangChain, l'équivalent de ton pipeline custom
ChromaDB + BM25 construit pendant le stage OCP -- pour comparer les deux
approches (from scratch vs framework standard du marché).

Cette partie ne nécessite AUCUN LLM -- elle ne fait que retrouver les
documents pertinents. La génération de réponse (partie 2, agent.py)
nécessite Ollama + Qwen2.5, à lancer chez toi.
"""

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# 1. CHARGEMENT DES DOCUMENTS
# DirectoryLoader charge tous les .txt d'un dossier -- équivalent à ce que
# tu faisais manuellement pour alimenter ChromaDB à l'OCP.
loader = DirectoryLoader("../data", glob="*.txt", loader_cls=TextLoader)
documents = loader.load()
print(f"{len(documents)} documents chargés\n")

# 2. CHUNKING
# On découpe chaque document en morceaux plus petits -- un LLM ne peut pas
# lire un document entier de 50 pages, et retrouver un chunk précis est
# plus efficace que de retrouver tout un document.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,      # ~300 caractères par chunk
    chunk_overlap=50,    # chevauchement pour ne pas couper une idée en deux
    separators=["\n\n", "\n", ". ", " "]
)
chunks = splitter.split_documents(documents)
print(f"{len(chunks)} chunks créés après découpage\n")

for i, chunk in enumerate(chunks[:2]):
    print(f"--- Chunk {i} (source: {chunk.metadata['source'].split('/')[-1]}) ---")
    print(chunk.page_content[:150], "...\n")


# 3. RETRIEVAL HYBRIDE : BM25 (mots-clés) + TF-IDF (similarité sémantique simple)
# C'est l'équivalent LangChain de ton hybride ChromaDB+BM25 à l'OCP.
# BM25 = bon pour les mots-clés exacts ("seuil critique 85°C")
# Embeddings/TF-IDF = bon pour les reformulations ("température maximale")

# BM25 retriever (mots-clés)
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 3

# Embeddings maison basés sur TF-IDF (pas de téléchargement de modèle nécessaire).
# En prod, tu utiliserais des embeddings neuronaux (OpenAI, Ollama nomic-embed-text...)
# -- ici on garde une version 100% locale et légère pour la démo.
class TfidfEmbeddings(Embeddings):
    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer().fit(texts)

    def embed_documents(self, texts):
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text):
        return self.vectorizer.transform([text]).toarray()[0].tolist()

all_texts = [c.page_content for c in chunks]
embeddings = TfidfEmbeddings(all_texts)
vectorstore = FAISS.from_documents(chunks, embeddings)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# EnsembleRetriever combine les deux scores (comme ton hybride custom)
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

# 4. TEST DU RETRIEVAL
queries = [
    "Que faire en cas de fuite de produit chimique ?",
    "Quel est le seuil de température critique ?",
    "Comment structurer un rapport d'incident ?",
]

for query in queries:
    print(f"\n{'='*60}\nQuestion : {query}\n{'='*60}")
    results = hybrid_retriever.invoke(query)
    for r in results[:2]:
        source = r.metadata["source"].split("/")[-1]
        print(f"[{source}] {r.page_content[:120]}...")
