# azure-ai-foundry-enterprise-blueprint

> **Production-grade reference implementation for Microsoft AI-103: Azure AI App and Agent Developer**
>
> Built as a consulting-grade capstone: every line maps to an exam objective, every pattern reflects enterprise field reality.

---

## What this repository is

A complete, working enterprise AI application that wires together all four AI-103 learning paths into a single production system. Not a demo. Not sample snippets. A real FastAPI application with multi-agent orchestration, hybrid RAG, responsible AI gates, and infrastructure-as-code — the kind of thing you'd deploy for an enterprise client on day one of an engagement.

```
User Request
     │
     ▼
┌──────────────────────────────────────────────────────────┐
│                 Enterprise Orchestrator                  │
│    Intent classifier → routes to the right module(s)    │
└────┬──────────┬──────────┬──────────┬────────────────────┘
     │          │          │          │
     ▼          ▼          ▼          ▼
 Generative  Agents    Language   Vision &
 AI / RAG   & MCP     & Speech   Knowledge
 (Day 1)   (Day 2)    (Day 3)    (Day 4)
     │          │          │          │
     └──────────┴──────────┴──────────┘
                     │
                     ▼
           Responsible AI Layer
     (content safety · groundedness · PII)
                     │
                     ▼
              Final Response
```

---

## AI-103 alignment

| Module | LP | Exam area | Files |
|---|---|---|---|
| RAG pipeline | Day 1 / LP1 | Generative AI (30-35%) | `src/generative_ai/rag_pipeline.py` |
| Responsible AI | Day 1 / LP1 | Generative AI (30-35%) | `src/generative_ai/responsible_ai.py` |
| Multi-agent orchestration | Day 2 / LP2 | Agentic solutions (30-35%) | `src/agents/multi_agent_orchestrator.py` |
| MCP integration | Day 2 / LP2 | Agentic solutions (30-35%) | `src/agents/mcp_integration.py` |
| Language + Speech | Day 3 / LP3 | Text analysis (10-15%) | `src/language_speech/language_speech.py` |
| Vision + Document Intelligence | Day 4 / LP4 | Computer vision (15-20%) | `src/vision_knowledge/vision_knowledge.py` |
| Enterprise orchestrator | Capstone | Plan & manage Azure AI (25-30%) | `src/enterprise_app/orchestrator.py` |
| Infrastructure as code | All LPs | Plan & manage Azure AI (25-30%) | `infra/main.bicep` |

---

## Architecture decisions

**Why a single FastAPI application?**
The exam tests integration, not isolation. Routing all capabilities through one orchestrator with a shared Responsible AI gate mirrors the architecture pattern Microsoft recommends in Azure AI Foundry guidance.

**Why rule-based intent detection?**
Low-latency, zero-cost, fully testable. The pattern is easy to replace with a fine-tuned classifier or an LLM-based structured-output call when production accuracy requirements demand it.

**Why HNSW vector search + BM25 + semantic reranking?**
This is the highest-quality retrieval pattern for enterprise knowledge bases. Vector alone misses exact keyword matches. BM25 alone misses semantic similarity. Semantic reranking (cross-encoder) corrects ranking errors from both. Use all three.

**Why synchronous tool calls wrapped in `asyncio.to_thread`?**
Azure SDK clients are synchronous. Wrapping in `to_thread` keeps the FastAPI event loop unblocked for concurrent requests without requiring a full async rewrite of every SDK call.

---

## Repository structure

```
azure-ai-foundry-enterprise-blueprint/
├── src/
│   ├── generative_ai/
│   │   ├── rag_pipeline.py         # Ingest → chunk → embed → index → retrieve → generate
│   │   └── responsible_ai.py       # Content safety · groundedness · PII
│   ├── agents/
│   │   ├── multi_agent_orchestrator.py  # Supervisor + Specialist pattern
│   │   └── mcp_integration.py           # MCP client & registry
│   ├── language_speech/
│   │   └── language_speech.py      # NLP · STT/TTS · translation · voice loop
│   ├── vision_knowledge/
│   │   └── vision_knowledge.py     # DALL-E · Content Understanding · Doc Intelligence · Knowledge Mining
│   └── enterprise_app/
│       ├── app.py                  # FastAPI application
│       ├── config.py               # Centralised Azure credential management
│       └── orchestrator.py         # Capstone integration layer
├── infra/
│   └── main.bicep                  # Bicep IaC: all Azure services in one deploy
├── notebooks/
│   └── Day1_Generative_AI.ipynb    # Interactive walkthrough
├── tests/
│   └── test_orchestrator.py        # Full test suite (offline — no Azure calls)
├── .env.sample                     # Environment variable template
├── requirements.txt
├── Makefile
└── pytest.ini
```

---

## Prerequisites

- Python 3.11 or higher
- Azure subscription with Contributor access
- Azure CLI: `az login`
- Microsoft Foundry hub (deploy with `make deploy` or use an existing hub)

---

## Quick start

### 1. Clone and set up

```bash
git clone https://github.com/YOUR_ORG/azure-ai-foundry-enterprise-blueprint
cd azure-ai-foundry-enterprise-blueprint
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Deploy Azure infrastructure

```bash
# One-command deployment of all required Azure services
make deploy
```

This provisions: Microsoft Foundry Hub · Azure OpenAI (GPT-4o, DALL-E 3, text-embedding-3-large) · Azure AI Search · Azure AI Language · Azure AI Speech · Azure Translator · Azure Document Intelligence · Azure Content Safety · Azure Key Vault · Azure Storage.

### 3. Configure environment

```bash
cp .env.sample .env
# Open .env and fill in endpoints and keys from the Azure Portal
# (or retrieve from Key Vault after deployment)
```

### 4. Bootstrap the knowledge base index

```bash
make init-index
```

### 5. Run the application

```bash
make run
# Application running at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### 6. Test the application

```bash
make test
```

---

## API reference

### `POST /query` — Universal endpoint

Routes any request to the right AI module. Intent is auto-detected unless overridden.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"text": "What is the company leave policy?"}'
```

Override intent:

```bash
curl -X POST http://localhost:8000/query \
  -d '{"text": "Analyse the customer feedback.", "intent": "text_analysis"}'
```

Valid intent values: `knowledge_query` · `agent_task` · `text_analysis` · `translate` · `document_extract` · `image_analyse` · `image_generate` · `complex`

### `POST /ingest` — Upload documents

```bash
curl -X POST "http://localhost:8000/ingest?title=HR+Policy&source=hr-portal&category=hr" \
  -F "file=@hr_policy.pdf"
```

### `POST /translate`

```bash
curl -X POST http://localhost:8000/translate \
  -d '{"text": "Hello, welcome to our platform.", "target_languages": ["fr", "de", "hi"]}'
```

### `POST /generate/image`

```bash
curl -X POST "http://localhost:8000/generate/image?prompt=Azure+data+centre+in+watercolour+style"
```

### `GET /health`

```bash
curl http://localhost:8000/health
```

---

## Running tests

The full test suite runs offline — no Azure credentials required.

```bash
make test
# or
pytest tests/ -v --asyncio-mode=auto
```

What is tested: intent detection · RAG chunking · Responsible AI gates (safe pass / blocked fail) · MCP client error handling · Language analytics error fallback · End-to-end orchestrator flow with mocked Azure calls

---

## Environment variables reference

| Variable | Required | Description |
|---|---|---|
| `AZURE_FOUNDRY_ENDPOINT` | Yes | Microsoft Foundry hub endpoint |
| `AZURE_FOUNDRY_PROJECT` | Yes | Foundry project name |
| `AZURE_SUBSCRIPTION_ID` | Yes | Azure subscription ID |
| `AZURE_RESOURCE_GROUP` | Yes | Resource group name |
| `AZURE_OPENAI_ENDPOINT` | Yes | Azure OpenAI endpoint |
| `AZURE_OPENAI_API_KEY` | Dev only | Use managed identity in production |
| `CHAT_DEPLOYMENT` | Yes | GPT-4o deployment name |
| `EMBEDDING_DEPLOYMENT` | Yes | text-embedding-3-large deployment name |
| `IMAGE_DEPLOYMENT` | Yes | DALL-E 3 deployment name |
| `AZURE_SEARCH_ENDPOINT` | Yes | Azure AI Search endpoint |
| `AZURE_SEARCH_KEY` | Dev only | Use managed identity in production |
| `AZURE_SEARCH_INDEX` | Yes | Index name (default: `enterprise-knowledge`) |
| `AZURE_LANGUAGE_ENDPOINT` | Yes | Azure AI Language endpoint |
| `AZURE_SPEECH_KEY` | Yes | Azure AI Speech key |
| `AZURE_SPEECH_REGION` | Yes | Speech region (e.g. `eastus`) |
| `AZURE_TRANSLATOR_KEY` | Yes | Azure Translator key |
| `AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT` | Yes | Document Intelligence endpoint |
| `AZURE_CONTENT_SAFETY_ENDPOINT` | Yes | Content Safety endpoint |
| `RESPONSIBLE_AI_ENABLED` | No | `true` / `false` (default: `true`) |
| `LOG_LEVEL` | No | `INFO` / `DEBUG` (default: `INFO`) |

---

## Deployment to Azure

### Container Apps (recommended)

```bash
# Build and push
az acr build --registry <your-acr> --image ai103-enterprise:latest .

# Deploy
az containerapp create \
  --name ai103-enterprise \
  --resource-group <your-rg> \
  --image <your-acr>.azurecr.io/ai103-enterprise:latest \
  --env-vars AZURE_FOUNDRY_ENDPOINT=... \
  --ingress external --target-port 8000
```

Use managed identity — never store keys in container environment variables in production. All keys should live in Azure Key Vault and be accessed via `DefaultAzureCredential`.

---

## Security notes

- `DefaultAzureCredential` is used throughout. In production (Azure-hosted), this resolves to managed identity with no secret handling.
- API keys in `.env` are for local development only. The `.env` file is in `.gitignore` — never commit it.
- The Responsible AI layer gates every request and response. Set `RESPONSIBLE_AI_ENABLED=true` in all production environments.
- PII is detected and redacted before any logging occurs.

---

## Contributing

This is a teaching repository. Issues, corrections, and improvements are welcome. For exam-specific content questions, raise an issue with the `ai-103` label.

---

## License

MIT — use freely for learning, consulting engagements, and client demonstrations.
