from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


# Minimal demo dataset. In a real app, load from a file or DB.
DEFAULT_INTENT_DATASET = [
    ("hi", "greeting"),
    ("hello", "greeting"),
    ("hey there", "greeting"),
    ("good morning", "greeting"),
    ("good evening", "greeting"),
    ("how are you", "smalltalk.how_are_you"),
    ("what's up", "smalltalk.how_are_you"),
    ("who are you", "bot.identity"),
    ("what can you do", "bot.capabilities"),
    ("help", "bot.help"),
    ("i need help", "bot.help"),
    ("thanks", "thanks"),
    ("thank you", "thanks"),
    ("bye", "goodbye"),
    ("goodbye", "goodbye"),
]


@dataclass
class IntentClassifier:
    pipeline: Pipeline

    def predict_intent(self, message_text: str) -> str:
        if not message_text or not message_text.strip():
            return "fallback"
        return str(self.pipeline.predict([message_text])[0])


def build_classifier(training_examples: List[Tuple[str, str]] | None = None) -> IntentClassifier:
    examples = training_examples or DEFAULT_INTENT_DATASET
    texts = [text for text, _ in examples]
    labels = [label for _, label in examples]

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=1.0,
                    strip_accents="unicode",
                ),
            ),
            ("clf", LinearSVC()),
        ]
    )
    pipeline.fit(texts, labels)
    return IntentClassifier(pipeline=pipeline)


def load_training_data_from_jsonl(path: str | Path) -> List[Tuple[str, str]]:
    dataset: List[Tuple[str, str]] = []
    path_obj = Path(path)
    if not path_obj.exists():
        return dataset
    with path_obj.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            intent = obj.get("intent", "fallback")
            if text:
                dataset.append((text, intent))
    return dataset

