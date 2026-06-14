# GitHub Setup Guide

Step-by-step instructions to push this repository to GitHub and have it
work as a runnable application for anyone who clones it.

---

## Step 1 — Create the GitHub repository

1. Go to https://github.com/new
2. Repository name: `azure-ai-103-enterprise`
3. Set to **Public** (for an MCT reference repo) or Private
4. **Do not** initialise with README, .gitignore, or licence — this repo has them already
5. Click **Create repository**

---

## Step 2 — Initialise and push from your machine

```bash
cd azure-ai-103-enterprise

git init
git add .
git commit -m "feat: initial enterprise AI-103 capstone — all four learning paths"

git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/azure-ai-103-enterprise.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username or organisation name.

---

## Step 3 — Protect the main branch (recommended for class repos)

In GitHub → Settings → Branches → Add rule:
- Branch name pattern: `main`
- Require pull request reviews before merging: checked
- Require status checks (CI) to pass: checked

---

## Step 4 — Add repository secrets for CI

In GitHub → Settings → Secrets and variables → Actions → New repository secret:

Add all variables from `.env.sample` as secrets. The CI workflow reads
them via `${{ secrets.AZURE_OPENAI_ENDPOINT }}` etc.

The test suite is fully mocked so **no Azure secrets are required for
`make test` to pass in CI**. Secrets are only needed for integration
testing against live endpoints.

---

## Step 5 — Verify the repository works for a new clone

```bash
git clone https://github.com/YOUR_USERNAME/azure-ai-103-enterprise
cd azure-ai-103-enterprise
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test   # should pass fully offline
```

---

## Step 6 — Add a GitHub Actions CI workflow (optional but recommended)

Create `.github/workflows/ci.yml`:

```yaml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: make test
      - run: make lint
```

This runs on every push and pull request — no Azure credentials needed
because all tests use mocks.

---

## Common issues

**`ModuleNotFoundError: No module named 'src'`**
Run commands from the repository root directory, not from inside `src/`.
The `src` layout requires the project root to be on the Python path.
`uvicorn` and `pytest` both handle this automatically when run from root.

**`KeyError` on environment variables at startup**
Copy `.env.sample` to `.env` and fill in your values before running.
The application reads from `.env` via `python-dotenv`.

**`azure.identity.CredentialUnavailableError` locally**
Run `az login` in your terminal. `DefaultAzureCredential` uses your
Azure CLI session locally and managed identity in Azure.

**Tests fail with import errors after renaming directories**
All source directories use underscore names (`generative_ai`, `agents`,
`language_speech`, `vision_knowledge`). Python package names cannot start
with a digit — do not rename them back to `01_generative` etc.
