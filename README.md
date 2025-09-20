# Menu Automation Microservice

This microservice combines **Menu Image → Text** (Google Document AI + parsing + LLM description generation) 
and **Text → Image** (image generation pipeline) into a single service, exposed over HTTP via FastAPI.

---

## 🚀 Features
- Accepts **menu images or PDFs** as input.
- Parses items, categories, variations, prices with high-accuracy pipeline (`Finalv2` logic preserved).
- Generates **short & long descriptions** using Vertex AI LLM.
- Classifies items as **Veg / Egg / Liquor**.
- Returns structured JSON with optional **item images**.
- Callback support: pushes results back to your system.

---

## 📦 Requirements

- Python 3.10+
- Google Cloud account with:
  - Document AI processor configured
  - Vertex AI enabled
- AWS S3 bucket (optional, for storing input/output files)

Install dependencies:

```bash
pip install -r requirements.txt
