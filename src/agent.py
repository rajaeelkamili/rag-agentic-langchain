"""
Projet 4 (partie 2/2) — Agent avec outils, orchestré via LangChain + Ollama.

A LANCER CHEZ TOI (pas dans le sandbox) :
    1. Installer Ollama : https://ollama.com
    2. `ollama pull qwen2.5:3b`   (même modèle que ton co-pilote OCP)
    3. `ollama serve`             (généralement lancé automatiquement)
    4. `python agent.py`

Ce script construit un agent qui décide LUI-MEME quel outil utiliser
selon la question posée -- c'est la différence entre RAG simple
(partie 1) et système agentic : l'agent orchestre plusieurs capacités.
"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
from retrieval import hybrid_retriever  # réutilise le retriever de la partie 1


# OUTIL 1 : recherche documentaire (le RAG de la partie 1, exposé comme outil)
@tool
def search_hse_documents(query: str) -> str:
    """Recherche dans la base documentaire HSE/procédures pour répondre
    à une question sur les procédures de sécurité, checklists, ou
    modèles de rapport d'incident."""
    results = hybrid_retriever.invoke(query)
    return "\n\n".join(
        f"[{r.metadata['source'].split('/')[-1]}] {r.page_content}"
        for r in results[:3]
    )


# OUTIL 2 : génération de checklist structurée
@tool
def generate_incident_checklist(incident_type: str) -> str:
    """Génère une checklist rapide à suivre pour un type d'incident donné
    (fuite, dépassement de seuil, panne équipement)."""
    checklists = {
        "fuite": "1. Évacuer la zone\n2. Activer l'alarme\n3. Contacter HSE (poste 4471)\n4. Ne pas colmater sans formation",
        "seuil": "1. Déclencher l'arrêt d'urgence\n2. Notifier le chef de poste\n3. Rédiger le rapport sous 2h",
        "panne": "1. Isoler l'équipement\n2. Notifier maintenance\n3. Documenter dans le rapport de poste",
    }
    for key, checklist in checklists.items():
        if key in incident_type.lower():
            return checklist
    return "Type d'incident non reconnu -- utiliser le modèle de rapport générique."


# L'AGENT
# create_agent construit un agent qui reçoit la liste d'outils et décide
# lui-même, à chaque requête, s'il doit chercher un document, générer une
# checklist, ou répondre directement -- c'est l'orchestration "agentic".
llm = ChatOllama(model="qwen2.5:3b", temperature=0)

agent = create_agent(
    model=llm,
    tools=[search_hse_documents, generate_incident_checklist],
    system_prompt=(
        "Tu es un co-pilote pour opérateurs de plant industriel. "
        "Utilise search_hse_documents pour toute question sur les procédures. "
        "Utilise generate_incident_checklist pour une action rapide en cas d'incident en cours. "
        "Réponds en français, de façon concise et actionnable."
    ),
)

if __name__ == "__main__":
    test_queries = [
        "Il y a une fuite dans la zone de stockage, que dois-je faire immédiatement ?",
        "Quelles sont les sections attendues dans un rapport d'incident ?",
    ]

    for query in test_queries:
        print(f"\n{'='*60}\nOpérateur : {query}\n{'='*60}")
        response = agent.invoke({"messages": [{"role": "user", "content": query}]})
        print(f"Agent : {response['messages'][-1].content}")
