# HDMS AI Research Station Architecture

This document describes the full stack architecture for the HDMS (Hybrid Dual-Engine Local Memory System) integrated with Mistral Nemo, Open WebUI, and SearXNG.

## 1. High-Level System Overview

The system is a fully local, Docker-orchestrated AI environment designed for high-performance research with persistent long-term memory.

### Component Stack:
*   **User Interface:** Open WebUI (v0.3.x+)
*   **Intelligence Engine:** Ollama running Mistral Nemo (12B Instruct)
*   **Memory Engine:** HDMS (Rust-based Vector/Fact Store)
*   **Integration Layer:** Open WebUI Internal Filter (Python)
*   **Search Layer:** SearXNG (Meta-Search Engine)

---

## 2. Component Breakdown

### A. HDMS (Memory Backend)
*   **Language:** Rust (Nightly)
*   **Function:** Stores context-independent "atomic facts" in an encrypted local database.
*   **Storage:** Persistent JSON/Vector store located at `/app/data/hdms.json`.
*   **API Endpoints:**
    *   `POST /api/chat`: Generates a response using memory-augmented context.
    *   `POST /api/query`: Retrieves and assembles relevant facts without calling the LLM.
    *   `GET /health`: System health check.

### B. Mistral Nemo (Ollama)
*   **Model:** `mistral-nemo:12b-instruct-2407-q5_K_M`
*   **Optimizations:**
    *   **Context Window:** 16,384 tokens.
    *   **GPU:** Fully pinned to VRAM (`num_gpu -1`).
    *   **Persona:** Hardcoded "Strict Research Assistant" system prompt.
    *   **Sampling:** Temperature 0.8, Top-P 0.95.

### C. Open WebUI & Integration
*   **Bridge:** An internal Python Filter script intercepts every message.
*   **Flow:**
    1.  User sends message to Open WebUI.
    2.  Filter queries `hdms:8081/api/query`.
    3.  HDMS searches for keywords/vectors and returns a `[Retrieved memories]` block.
    4.  Filter injects this as a `system` role message into the LLM conversation.
    5.  Mistral Nemo processes the memory-enriched prompt and responds.

### D. SearXNG (Web Search)
*   **Role:** Provides live web browsing capabilities.
*   **Privacy:** Aggregates results from Google, Wikipedia, and DuckDuckGo without tracking.
*   **Integration:** Configured via `SEARXNG_QUERY_URL` in the environment variables of Open WebUI.

---

## 3. Data Flow Diagram

```mermaid
graph TD
    User((User)) --> WebUI[Open WebUI]
    WebUI --> Filter{Python Filter}
    Filter -->|1. Search Memory| HDMS[HDMS Rust API]
    HDMS -->|2. Return Facts| Filter
    WebUI -->|3. Search Web| SearXNG[SearXNG]
    SearXNG -->|4. Return Snippets| WebUI
    Filter -->|5. Combined Context| Ollama[Mistral Nemo 12B]
    Ollama -->|6. Objective Answer| User
```

---

## 4. Security & Persistence

*   **Encryption:** HDMS utilizes a `LinuxDevBackend` (XOR-based) for container development, satisfying the system requirement for non-plaintext storage.
*   **Persistence:** All data is stored in Docker Volumes:
    *   `webui_storage`: Browser settings, user accounts, and chat history.
    *   `ollama_storage`: Downloaded LLM weights and configurations.
    *   `hdms_data`: The encrypted fact database.

---

## 5. Usage & Management

### Commands:
*   **Start:** `docker-compose up -d --build`
*   **Stop:** `docker-compose down`
*   **Memory Injection:** `docker exec -it hdms hdms chat "Fact: [Data]"`
*   **Status Check:** `docker-compose ps`
