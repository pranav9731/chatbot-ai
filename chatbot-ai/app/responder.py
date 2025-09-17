from __future__ import annotations

from typing import Dict


INTENT_TO_RESPONSE: Dict[str, str] = {
    "greeting": "Hi! I'm your Python + Flask chatbot. How can I help?",
    "smalltalk.how_are_you": "I'm just code, but I'm running great! How are you?",
    "bot.identity": "I'm a simple NLP-powered chatbot built with Flask and scikit-learn.",
    "bot.capabilities": "I can classify intents from short messages and provide quick replies.",
    "bot.help": "Try saying 'hi', asking 'who are you', or say 'bye'.",
    "thanks": "You're welcome!",
    "goodbye": "Goodbye! Talk soon.",
    "fallback": "Sorry, I didn't get that. Could you rephrase?",
}


def generate_response(intent_label: str) -> str:
    return INTENT_TO_RESPONSE.get(intent_label, INTENT_TO_RESPONSE["fallback"])

