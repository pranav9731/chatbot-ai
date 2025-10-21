# In app/routes.py

from __future__ import annotations
from flask import Blueprint, current_app, jsonify, render_template, request, Response
from .responder import generate_response
from collections.abc import Iterable

bp = Blueprint("routes", __name__)


@bp.get("/")
def index():
    return render_template("index.html")

# This is a helper function to turn a simple string into a stream
def stream_string_as_chunks(s: str):
    """Helper to turn a simple string into a single-item stream."""
    yield s

@bp.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    history = payload.get("history", [])
    if not history:
        # Return a proper JSON error response
        return jsonify({"error": "history is required"}), 400

    latest_message = history[-1]['parts'][0]['text']

    classifier = current_app.config.get("INTENT_CLASSIFIER")
    intent = classifier.predict_intent(latest_message) if classifier else "fallback"
    
    response = generate_response(intent, history)

    # Check if the response is a stream (an Iterable but not a string)
    if isinstance(response, Iterable) and not isinstance(response, str):
        return Response(response, mimetype='text/plain')
    
    # If it's just a regular string, wrap it in our helper and return as a stream
    return Response(stream_string_as_chunks(response), mimetype='text/plain')