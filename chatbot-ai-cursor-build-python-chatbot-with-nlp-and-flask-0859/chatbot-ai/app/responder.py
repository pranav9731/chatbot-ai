from __future__ import annotations
from typing import Dict, Iterable
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from threading import Thread

# --- Model Loading (Reverting to the standard, non-quantized version) ---
print("Loading local AI model (google/gemma-2b-it)...")
model_id = "google/gemma-2b-it"
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print("Local AI model (Gemma) loaded successfully!")
except Exception as e:
    print(f"Failed to load the local AI model. Error: {e}")
    model = None
    tokenizer = None

# --- Predefined Responses ---
INTENT_TO_RESPONSE: Dict[str, str] = {
    "greeting": "Hi! I'm your locally-run AI chatbot. How can I help?",
    "smalltalk.how_are_you": "I'm just code, but I'm running great right here on your computer!",
    "bot.identity": "I'm a simple NLP-powered chatbot running a local open-source model.",
    "bot.capabilities": "I can classify intents and generate text for more complex questions.",
    "bot.help": "Try saying 'hi', asking 'who are you', or ask me a complex question!",
    "thanks": "You're welcome!",
    "goodbye": "Goodbye! Talk soon.",
    "fallback": "Sorry, I didn't get that. Could you rephrase?",
}

# --- Response Generation ---
def generate_response(intent_label: str, history: list) -> str | Iterable[str]:
    if intent_label != "fallback":
        return INTENT_TO_RESPONSE.get(intent_label, INTENT_TO_RESPONSE["fallback"])
    
    if not model or not tokenizer:
        return "Error: The local AI model is not available. Please check the server logs."

    chat = []
    for turn in history:
        role = "user" if turn['role'] in ['user', 'human'] else "model"
        chat.append({"role": role, "content": turn['parts'][0]['text']})

    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(inputs, streamer=streamer, max_new_tokens=512)
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    
    return streamer