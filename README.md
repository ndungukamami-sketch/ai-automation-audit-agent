# 🤖 AI Automation Audit Agent

> **An intelligent workflow analysis system that scans your business documents and surfaces automation opportunities across Make.com, Zapier, Airtable, Slack, and CRMs — powered by RAG + LLM reasoning.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1+-orange.svg)](https://langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Demo Workflow](#-demo-workflow)
- [API Reference](#-api-reference)
- [Output Format](#-output-format)
- [Screenshots](#-screenshots)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🧠 Overview

The **AI Automation Audit Agent** ingests your business documentation — SOPs, Loom transcripts, Notion exports, workflow descriptions, and CSV operational logs — then uses a RAG (Retrieval-Augmented Generation) pipeline to reason about every process and surface automation opportunities with implementation blueprints.

**What it detects:**
- Manual data entry between systems
- Repetitive human notification tasks
- Multi-app copy-paste workflows
- Slow lead response processes
- Human-gated approval chains

**What it produces:**
- A prioritized automation roadmap
- Platform-specific automation blueprints (Make.com, Zapier)
- Estimated time savings per workflow
- Complexity ratings for each automation
- Structured JSON output ready for engineering handoff

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│                    Streamlit Web App (Port 8501)                │
└──────────────────────────┬──────────────────────────────────────┘
                           │ HTTP
┌──────────────────────────▼──────────────────────────────────────┐
│                       FASTAPI BACKEND                           │
│                         (Port 8000)                             │
│  POST /analyze  │  GET /status  │  GET /reports  │  GET /health │
└──────┬───────────────────────────────────────────┬──────────────┘
       │                                           │
┌──────▼──────────────┐              ┌─────────────▼──────────────┐
│   INGESTION LAYER   │              │       AGENT LAYER           │
│                     │              │                             │
│  document_loader.py │              │  workflow_analyzer.py       │
│  • PDF parser       │              │  • LLM reasoning chain      │
│  • DOCX parser      │              │                             │
│  • TXT/MD parser    │              │  automation_detector.py     │
│  • CSV parser       │              │  • Pattern matching         │
│  • Notion export    │              │  • Pain point scoring       │
│                     │              │                             │
│  embedding_pipeline │              │  blueprint_generator.py     │
│  • Chunk text       │              │  • Make.com JSON builder    │
│  • OpenAI Embed     │              │  • Zapier flow builder      │
└──────┬──────────────┘              └─────────────────────────────┘
       │
┌──────▼──────────────┐
│   VECTOR DATABASE   │
│     ChromaDB        │
│  • Semantic search  │
│  • MMR retrieval    │
│  • Metadata filter  │
└─────────────────────┘
```

### Pipeline Flow

```
User Upload
    │
    ▼
Document Parsing (PDF/DOCX/TXT/CSV/Notion)
    │
    ▼
Text Chunking & Cleaning
    │
    ▼
OpenAI Embeddings → ChromaDB Vector Store
    │
    ▼
Semantic Retrieval (MMR Search)
    │
    ▼
LLM Workflow Analysis (GPT-4o / Claude / Ollama)
    │
    ▼
Automation Opportunity Detection
    │
    ▼
Blueprint Generation (Make.com / Zapier)
    │
    ▼
Structured JSON Report + Roadmap
```

---

## ✨ Features

### Document Ingestion
- ✅ PDF SOPs and manuals
- ✅ DOCX process documents
- ✅ Plain text and Markdown files
- ✅ CSV operational logs
- ✅ Notion HTML/MD exports
- ✅ Loom transcripts (text)

### Intelligent Analysis
- ✅ Identifies manual data entry patterns
- ✅ Detects repetitive notification tasks
- ✅ Maps multi-app workflow dependencies
- ✅ Scores automation potential (1–10)
- ✅ Estimates weekly time savings
- ✅ Rates implementation complexity

### Automation Blueprints
- ✅ Make.com scenario JSON structure
- ✅ Zapier Zap outline
- ✅ Step-by-step implementation guide
- ✅ Required app connections list
- ✅ Trigger + action mapping

### Output & Reporting
- ✅ Structured JSON report
- ✅ Prioritized roadmap (Quick Wins → Strategic)
- ✅ Per-automation ROI estimates
- ✅ Downloadable report from UI
- ✅ REST API for programmatic access

---

## 📦 Installation

### Prerequisites

- Python 3.10+
- OpenAI API key (or compatible LLM endpoint)
- 4GB RAM minimum (8GB recommended for large document sets)

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/ai-automation-audit-agent.git
cd ai-automation-audit-agent
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

```bash
cp .env.example .env
# Edit .env with your API keys
```

---

## ⚙️ Configuration

Create a `.env` file in the project root:

```env
# LLM Configuration
OPENAI_API_KEY=sk-...                     # Required for OpenAI
OPENAI_MODEL=gpt-4o                       # or gpt-4-turbo, gpt-3.5-turbo
OPENAI_BASE_URL=https://api.openai.com/v1 # Override for Ollama/LM Studio

# Vector Database
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION_NAME=workflow_docs

# Ingestion Settings
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
MAX_RETRIEVAL_DOCS=8

# API Settings
API_HOST=0.0.0.0
API_PORT=8000
API_SECRET_KEY=your-secret-key-here

# UI Settings
STREAMLIT_PORT=8501

# Analysis Settings
MAX_PAIN_POINTS=10
MAX_AUTOMATIONS=15
ENABLE_BLUEPRINT_GENERATION=true
```

### Using Ollama (Local LLM — No API Key Required)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull llama3.1

# Set in .env
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_MODEL=llama3.1
```

---

## 🚀 Usage

### Option A: Full Stack (Recommended)

**Terminal 1 — Start the API:**
```bash
python main.py
# FastAPI running at http://localhost:8000
# Docs at http://localhost:8000/docs
```

**Terminal 2 — Start the UI:**
```bash
streamlit run ui/streamlit_app.py
# UI running at http://localhost:8501
```

### Option B: API Only

```bash
python main.py
```

Then POST your documents:

```bash
curl -X POST http://localhost:8000/analyze \
  -F "files=@examples/sample_sop.txt" \
  -F "company_context=B2B SaaS company, 20 employees, uses HubSpot and Slack"
```

### Option C: Quick CLI Analysis

```bash
python -c "
from ingestion.document_loader import DocumentLoader
from ingestion.embedding_pipeline import EmbeddingPipeline
from agents.workflow_analyzer import WorkflowAnalyzer
from config import settings

# Load and analyze
loader = DocumentLoader()
docs = loader.load_file('examples/sample_sop.txt')

pipeline = EmbeddingPipeline()
pipeline.embed_documents(docs)

analyzer = WorkflowAnalyzer()
report = analyzer.analyze(company_context='B2B SaaS startup')
print(report)
"
```

---

## 🎬 Demo Workflow

Here is an end-to-end demo using the included sample SOP:

### Step 1: Upload the Sample SOP
```
examples/sample_sop.txt — A fictional sales & onboarding process for AcmeCorp
```

### Step 2: Set Company Context
```
AcmeCorp is a 15-person B2B SaaS company.
We use HubSpot CRM, Slack, Notion, Google Sheets, and Gmail.
Our sales team manually updates the CRM after every call.
New client onboarding involves 8 manual steps.
```

### Step 3: Run Analysis
```bash
curl -X POST http://localhost:8000/analyze \
  -F "files=@examples/sample_sop.txt" \
  -F "company_context=AcmeCorp is a 15-person B2B SaaS company..."
```

### Step 4: Example Output

```json
{
  "workflow_summary": "AcmeCorp's current operations involve significant manual effort across sales, onboarding, and client communication workflows. The team manually transfers data between HubSpot, Google Sheets, and Slack approximately 40+ times per week, representing a high-value automation target...",
  "identified_pain_points": [
    {
      "title": "Manual CRM Updates After Sales Calls",
      "description": "Sales reps spend 15–20 minutes after each call manually logging notes and updating HubSpot deal stages in Google Sheets",
      "frequency": "daily",
      "estimated_hours_wasted_per_week": 6,
      "automation_potential_score": 9
    }
  ],
  "automation_opportunities": [
    {
      "title": "Lead Form → CRM + Slack + Email Automation",
      "description": "Automatically process new inbound leads without human intervention",
      "trigger": "New form submission on website",
      "actions": [
        "Create contact record in HubSpot",
        "Post notification to #new-leads Slack channel",
        "Send personalized welcome email via Gmail",
        "Add row to Google Sheets pipeline tracker",
        "Create follow-up task assigned to SDR"
      ],
      "estimated_time_saved_hours_per_week": 4.5,
      "complexity": "low",
      "platform": "Make.com",
      "roi_score": 9
    }
  ],
  "automation_roadmap": [...],
  "make_blueprints": [...]
}
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/analyze` | Upload docs and run full analysis |
| `GET` | `/reports/{report_id}` | Retrieve a saved report |
| `GET` | `/reports` | List all reports |
| `DELETE` | `/reports/{report_id}` | Delete a report |
| `POST` | `/reset` | Clear vector store |
| `GET` | `/docs` | Interactive Swagger UI |

### POST /analyze

**Form Data:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `files` | `File[]` | Yes | SOP, transcript, CSV, Notion export |
| `company_context` | `string` | No | Business context for better results |
| `platforms` | `string` | No | Target platforms (make,zapier,airtable) |

---

## 📤 Output Format

```json
{
  "report_id": "uuid-v4",
  "generated_at": "2024-01-15T10:30:00Z",
  "company_context": "string",
  "workflow_summary": "string",
  "identified_pain_points": [
    {
      "title": "string",
      "description": "string",
      "frequency": "hourly | daily | weekly | monthly",
      "estimated_hours_wasted_per_week": 0.0,
      "automation_potential_score": 0
    }
  ],
  "automation_opportunities": [
    {
      "title": "string",
      "description": "string",
      "trigger": "string",
      "actions": ["string"],
      "estimated_time_saved_hours_per_week": 0.0,
      "complexity": "low | medium | high",
      "platform": "make.com | zapier | n8n | native",
      "roi_score": 0,
      "implementation_steps": ["string"]
    }
  ],
  "automation_roadmap": [
    {
      "phase": "Quick Wins | Medium Term | Strategic",
      "automations": ["string"],
      "estimated_total_hours_saved_per_week": 0.0,
      "timeline": "string"
    }
  ],
  "make_blueprints": [
    {
      "name": "string",
      "trigger_module": "string",
      "action_modules": ["string"],
      "scenario_json": {}
    }
  ],
  "total_estimated_hours_saved_per_week": 0.0,
  "total_automations_identified": 0
}
```

---

## 📸 Screenshots

> **Add screenshots here after setup**

| View | Description |
|------|-------------|
| `screenshots/upload.png` | Document upload interface |
| `screenshots/analysis.png` | Running analysis with progress |
| `screenshots/report.png` | Full audit report view |
| `screenshots/roadmap.png` | Prioritized automation roadmap |
| `screenshots/blueprint.png` | Make.com blueprint output |

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

```bash
# Fork the repo, then:
git clone https://github.com/yourusername/ai-automation-audit-agent.git
cd ai-automation-audit-agent
git checkout -b feature/your-feature-name

# Make changes, then:
git commit -m "feat: your feature description"
git push origin feature/your-feature-name
# Open a Pull Request
```

### Development Setup

```bash
pip install -r requirements.txt
pip install pytest black isort mypy

# Run tests
pytest tests/

# Format code
black . && isort .
```

### Areas for Contribution

- [ ] Add Zapier Zap JSON export format
- [ ] Support Google Drive document ingestion
- [ ] Add n8n workflow blueprint generation
- [ ] Build cost estimation model
- [ ] Add multi-language document support
- [ ] Create Notion integration for direct export
- [ ] Add workflow diagram generation (Mermaid)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

Built with:
- [LangChain](https://langchain.com/) — LLM orchestration
- [ChromaDB](https://trychroma.com/) — Vector database
- [FastAPI](https://fastapi.tiangolo.com/) — API framework
- [Streamlit](https://streamlit.io/) — UI framework
- [OpenAI](https://openai.com/) — LLM & embeddings

---

*Built for AI automation engineers who want to deliver real business value, fast.*
