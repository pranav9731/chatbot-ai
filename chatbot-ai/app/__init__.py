from __future__ import annotations

from flask import Flask

from .nlp import build_classifier


def create_app() -> Flask:
    app = Flask(__name__)

    # Build classifier at startup; lightweight for demo purposes
    app.config["INTENT_CLASSIFIER"] = build_classifier()

    # Register routes
    from .routes import bp as routes_bp  # local import to avoid circulars

    app.register_blueprint(routes_bp)
    return app

