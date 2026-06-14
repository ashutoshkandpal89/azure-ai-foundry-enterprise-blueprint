.PHONY: deploy run run-ui test lint clean setup

# ── Setup ──────────────────────────────────────────────────────────────────────
setup:
	pip install -r requirements.txt

# ── Infrastructure ─────────────────────────────────────────────────────────────
deploy:
	@echo "Deploying Azure infrastructure …"
	az deployment group create \
		--resource-group $$(grep AZURE_RESOURCE_GROUP .env | cut -d= -f2) \
		--template-file infra/main.bicep \
		--parameters @infra/params.json
	@echo "Infrastructure deployed."

# ── Application ────────────────────────────────────────────────────────────────
run:
	@echo "Starting enterprise AI application …"
	uvicorn src.enterprise_app.app:app --host 0.0.0.0 --port $${APP_PORT:-8000} --reload

run-ui:
	@echo "Starting Streamlit demo UI …"
	streamlit run src/enterprise_app/ui.py

# ── Quality ────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --asyncio-mode=auto

lint:
	ruff check src/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete

# ── Azure Search index bootstrap ──────────────────────────────────────────────
init-index:
	python -c "from src.enterprise_app.config import config; \
	           from src.generative_ai.rag_pipeline import RAGPipeline; \
	           r = RAGPipeline(config.search.endpoint, config.search.key, config.search.index, \
	                           config.openai.endpoint, config.openai.api_key, config.openai.api_version, \
	                           config.openai.chat_deployment, config.openai.embedding_deployment); \
	           r.create_index(); print('Index created.')"
