# Chatbot AI (Python + Flask + scikit-learn)

A minimal chatbot using an NLP intent classifier (`TfidfVectorizer` + `LinearSVC`) served with Flask.

## Quickstart

1) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Run the app

```bash
python run.py
```

Open `http://localhost:8000` in your browser.

## Structure

- `app/__init__.py`: Flask app factory and classifier bootstrapping
- `app/nlp.py`: Intent classifier build and predict
- `app/responder.py`: Intent-to-response mapping
- `app/routes.py`: HTML page and `/api/chat` endpoint
- `app/templates/index.html`: Simple chat UI
- `app/static/css/styles.css`: Styling

## Training data

For demo, a small built-in dataset is used (see `app/nlp.py`). To extend, create a JSONL file where each line is:

```json
{"text": "hello there", "intent": "greeting"}
```

Then load it with `load_training_data_from_jsonl()` and rebuild the classifier.
