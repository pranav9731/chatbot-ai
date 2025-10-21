from __future__ import annotations

from flask import Flask

from .nlp import build_classifier

import os

def create_app() -> Flask:
    app = Flask(__name__)

    # Build classifier at startup; lightweight for demo purposes
    app.config["INTENT_CLASSIFIER"] = build_classifier()

    #implementing openai api key
    app.config['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY')

    # Register routes
    from .routes import bp as routes_bp  # local import to avoid circulars

    app.register_blueprint(routes_bp)
    return app

