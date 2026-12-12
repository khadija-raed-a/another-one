# NEXUS — Shipping Decision Intelligence

A Streamlit decision-support dashboard for comparing shipping providers using AHP and TOPSIS.

## Project structure

```text
NEXUS/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── src/
    ├── __init__.py
    └── algorithms.py
```

## Run locally

Python 3.11–3.13 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy a shareable public link with Streamlit Community Cloud

1. Create a GitHub repository and upload the **contents of this folder** to its root.
2. Visit https://share.streamlit.io and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. Streamlit Community Cloud will create a URL ending in `streamlit.app`.
5. In the app's Sharing settings, choose public access if you want anyone with the link to open it.

The Streamlit Cloud deployment must use `app.py` at the repository root. Keep `src/algorithms.py` and `src/__init__.py` in the `src` folder so the import `from src.algorithms import ...` resolves.

## Notes

- Do not upload private credentials or `.streamlit/secrets.toml` to GitHub.
- Uploaded CSV/Excel data is handled in the app session and is not bundled in this deployment package.
- This is a student/project demonstration deployment; review privacy and data handling before uploading real customer or commercially sensitive information.
