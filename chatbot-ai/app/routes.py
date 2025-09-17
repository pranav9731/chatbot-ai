from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from .responder import generate_response


bp = Blueprint("routes", __name__)


@bp.get("/")
def index():
    return render_template("index.html")


@bp.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify({"error": "message is required"}), 400

    classifier = current_app.config.get("INTENT_CLASSIFIER")
    intent = classifier.predict_intent(message) if classifier else "fallback"
    response_text = generate_response(intent)
    return jsonify({"intent": intent, "response": response_text})

