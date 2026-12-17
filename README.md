# RAG & agentic AI with LangChain

[![CI](https://github.com/rajaeelkamili/rag-agentic-langchain/actions/workflows/ci.yml/badge.svg)](https://github.com/rajaeelkamili/rag-agentic-langchain/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.11-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **English summary.** Hybrid RAG (BM25 and a vector index) and an agent that decides by itself which tool to call, built with LangChain and a small local model (Qwen2.5 through Ollama). It re-implements the architecture of an agentic co-pilot from my internship, to compare a custom pipeline with a standard framework.

Réimplémentation, avec LangChain, de l'architecture du co-pilote agentique conçu pendant le stage OCP Jorf Lasfar, pour comparer une implémentation custom à un framework standard du marché.

## Objectif

- Comparer un pipeline RAG hybride custom (ChromaDB + BM25, projet OCP) à l'implémentation équivalente avec LangChain
- Construire un agent capable de choisir lui-même entre plusieurs outils selon la question posée (recherche documentaire vs génération de checklist)

## Architecture

```mermaid
flowchart LR
  Q[Question] --> A[Agent LangChain<br/>Qwen2.5 3B via Ollama]
  A -->|search_hse_documents| R[Hybrid retrieval<br/>BM25 + FAISS]
  A -->|generate_incident_checklist| C[Structured generation]
  R --> G[Grounded answer]
  C --> G
```

**Partie 1 — Retrieval (`src/retrieval.py`, testable sans LLM)**
- Chargement et chunking de documents (`RecursiveCharacterTextSplitter`)
- Retrieval hybride : `BM25Retriever` (mots-clés) + `FAISS` avec embeddings TF-IDF maison (similarité), combinés via `EnsembleRetriever`
- Équivalent du hybride ChromaDB+BM25 construit à l'OCP, mais avec les abstractions standards de LangChain

**Partie 2 — Agent (`src/agent.py`, nécessite Ollama)**
- Deux outils : `search_hse_documents` (RAG de la partie 1) et `generate_incident_checklist` (génération structurée)
- `create_agent` de LangChain orchestre la décision : l'agent choisit lui-même quel outil appeler selon la requête
- Modèle : Qwen2.5 3B via Ollama (même modèle que le co-pilote OCP)

## Exemple de sortie (retrieval, sans LLM)

![Sortie réelle de retrieval.py](docs/retrieval-output.webp)

## Comparaison avec l'implémentation OCP

| | Custom (OCP) | LangChain (ce projet) |
|---|---|---|
| Retrieval | ChromaDB + BM25 fait main | `EnsembleRetriever` (BM25Retriever + FAISS) |
| Orchestration | Logique custom en FastAPI | `create_agent` avec function calling |
| Modèle | Qwen2.5 3B (Ollama) | Qwen2.5 3B (Ollama) — identique |
| Avantage custom | Contrôle total, pas de dépendance framework | — |
| Avantage LangChain | Moins de code, abstractions testées, plus rapide à itérer | — |

## Lancer le projet

```bash
pip install -r requirements.txt

# Partie 1 (fonctionne partout, aucune dépendance externe)
cd src
python retrieval.py

# Partie 2 (nécessite Ollama)
# 1. Installer Ollama : https://ollama.com
# 2. ollama pull qwen2.5:3b
# 3. python agent.py
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Les tests tournent aussi dans la CI à chaque push. Ils vérifient que le bon document est retrouvé pour chaque question type, sans LLM.

## Prochaines améliorations possibles

- Remplacer les embeddings TF-IDF par des embeddings neuronaux locaux (`nomic-embed-text` via Ollama)
- Ajouter un outil de web search pour les questions hors base documentaire
- Comparer les temps de réponse custom vs LangChain sur un même corpus de test
