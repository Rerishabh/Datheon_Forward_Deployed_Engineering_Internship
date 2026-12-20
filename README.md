# Datheon Forward Deployed Engineering Internship

Repository for the **Datheon Forward Deployed Engineering Internship (Batch 01 — SRM University-AP)**.

---

## Projects Overview

### Task 2: Enterprise Multi-Tenant RAG with RBAC (`task-2-multi-tenant-rag-rbac/`)
An enterprise-grade Retrieval-Augmented Generation (RAG) system featuring strict multi-tenant data isolation and Role-Based Access Control (RBAC). Ensures that document ingestion, vector indexing, retrieval, and LLM response generation enforce tenant boundaries and user permission policies.

### Task 3: Autonomous Field Agent for ERP/CRM Tool Orchestration (`task-3-autonomous-field-agent/`)
An autonomous AI field agent designed to orchestrate multi-step workflows across Enterprise Resource Planning (ERP) and Customer Relationship Management (CRM) tools. Supports structured tool calling, state management, error recovery, and auditable action execution.

---

## Repository Structure

```text
Datheon_Forward_Deployed_Engineering_Internship/
├── .gitignore
├── README.md
├── task-2-multi-tenant-rag-rbac/
│   ├── .env.example
│   ├── README.md
│   ├── requirements.txt
│   ├── src/
│   └── tests/
└── task-3-autonomous-field-agent/
    ├── .env.example
    ├── README.md
    ├── requirements.txt
    ├── src/
    └── tests/
```

---

## Tech Stack

- **Language:** Python 3.11+
- **LLM & Agent Orchestration:** LangChain / LangGraph / OpenAI-compatible APIs
- **Vector Stores & Retrieval:** ChromaDB / FAISS
- **API & Backend:** FastAPI, Pydantic
- **Testing:** Pytest

---

## Internship Details

- **Program:** Datheon Forward Deployed Engineering Internship
- **Batch:** Batch 01
- **Institution:** SRM University-AP
