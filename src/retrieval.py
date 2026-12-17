"""
RAG avec LangChain (partie 1/2) : chunking et retrieval hybride.

Équivalent, avec les abstractions de LangChain, du pipeline ChromaDB + BM25
conçu pendant le stage OCP. Cette partie ne nécessite aucun LLM : elle retrouve
seulement les passages pertinents. L'agent (agent.py) l'utilise comme outil.
"""

from pathlib import Path

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TfidfEmbeddings(Embeddings):
    """Embeddings TF-IDF : 100 % locaux, sans modèle à télécharger."""

    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer().fit(texts)

    def embed_documents(self, texts):
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text):
        return self.vectorizer.transform([text]).toarray()[0].tolist()


def load_chunks(data_dir=DATA_DIR):
    """Charge les .txt du dossier et les découpe en passages d'environ 300 caractères."""
    loader = DirectoryLoader(
        str(data_dir), glob="*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,  # évite de couper une idée en deux
        separators=["\n\n", "\n", ". ", " "],
    )
    return splitter.split_documents(loader.load())


def build_retriever(chunks, k=3):
    """Combine BM25 (mots-clés exacts) et FAISS sur TF-IDF (similarité)."""
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = k
    store = FAISS.from_documents(chunks, TfidfEmbeddings([c.page_content for c in chunks]))
    return EnsembleRetriever(
        retrievers=[bm25, store.as_retriever(search_kwargs={"k": k})],
        weights=[0.5, 0.5],
    )


def source_name(document):
    """Nom du fichier d'origine, quel que soit le système (Windows, Linux, macOS)."""
    return Path(document.metadata["source"]).name


chunks = load_chunks()
hybrid_retriever = build_retriever(chunks)


if __name__ == "__main__":
    print(f"{len(chunks)} chunks créés après découpage")
    for query in [
        "Que faire en cas de fuite de produit chimique ?",
        "Quel est le seuil de température critique ?",
        "Comment structurer un rapport d'incident ?",
    ]:
        print(f"\n{'=' * 60}\nQuestion : {query}\n{'=' * 60}")
        for r in hybrid_retriever.invoke(query)[:2]:
            print(f"[{source_name(r)}] {r.page_content[:120]}...")
