# Multi-PDF Document RAG Application

A Streamlit RAG application that indexes multiple PDF files together using FAISS and answers questions with OpenAI models.

## Features
- Upload multiple PDFs in one session.
- Extract and split PDF pages into overlapping chunks.
- Preserve source filenames and page numbers.
- Build one combined FAISS index using `text-embedding-3-small`.
- Chat-style interface using `gpt-4o-mini`.
- Reset the old index and conversation when the selected PDF collection changes.
- Show retrieved source PDF names and page numbers.

## Run locally

Requires Python 3.10+ and an OpenAI API key.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\\Scripts\\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Create `.env` in the project root:
```env
OPENAI_API_KEY=your_actual_openai_api_key
```

Run:
```bash
streamlit run app.py
```

Never commit `.env` or a real API key.

## Publish to GitHub

1. Create a new **private** repository on GitHub, e.g. `multi-pdf-rag-app`.
2. Open a terminal in this project folder and run:

```bash
git init
git add .
git commit -m "Initial multi-PDF RAG application"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/multi-pdf-rag-app.git
git push -u origin main
```

Replace `YOUR_GITHUB_USERNAME` with your GitHub username. Authenticate with GitHub when prompted.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/.
2. Create an app and select your private repository, `main` branch, and `app.py`.
3. Open the app settings and add this under **Secrets**:

```toml
OPENAI_API_KEY = "your_actual_openai_api_key"
```

4. Save and deploy.
5. Configure app sharing to allow only invited colleagues, and invite them by email.

Deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

## Important deployment notes

- Each user's Streamlit session has its own in-memory index and chat history. PDFs uploaded by one user are not automatically shared with other users.
- The FAISS index is in memory and is not durable across app restarts or session loss.
- Users of the app can generate API costs against the configured OpenAI key. Set usage limits and monitor usage.
- Confirm your organization's data-handling requirements before uploading confidential documents.
- Streamlit Community Cloud private-app availability and sharing limits may depend on current plan/workspace policy.
- This starter project relies on hosting-platform sharing controls; it does not implement a separate role-management system.
- Scanned/image-only PDFs need OCR; OCR is not included.

## Troubleshooting

If the API key is missing, check `.env` locally or the app's Streamlit Secrets online. If FAISS installation fails on Windows, try a supported Python version or deploy from a Linux environment.
