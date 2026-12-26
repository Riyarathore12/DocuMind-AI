# DocuMind AI — Day 19/30
A lightweight document intelligence prototype with TF-IDF evidence retrieval, source references, extractive summaries, regex entity extraction, comparison and analytics. Supports PDF, DOCX, TXT and image OCR (requires Tesseract). No external LLM API required. This is not generative RAG or dense semantic search; scanned PDF OCR is not implemented.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Install Tesseract separately for image OCR. For Streamlit Community Cloud, upload this directory to GitHub, select app.py as entrypoint and deploy. packages.txt requests Tesseract on Linux. Do not upload confidential documents to public deployments.
