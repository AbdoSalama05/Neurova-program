import os

import joblib

from Preprocessing_pipeline import detect_language
from english_model import predict_english_sentiment
from arabic_model import predict_arabic_sentiment

_LANG_MODEL_PATH = os.path.join(os.path.dirname(__file__), "language_classifier_weights.pkl")

_language_classifier = joblib.load(_LANG_MODEL_PATH)


def run_pipeline(user_text: str) -> dict:
    language = detect_language(user_text, _language_classifier)

    if language == "arabic":
        sentiment = predict_arabic_sentiment(user_text)
    else:
        sentiment = predict_english_sentiment(user_text)

    return {
        "User Text": user_text,
        "Language": language.capitalize(),
        "Sentiment Classification": sentiment,
    }


def print_result(result: dict) -> None:
    print("-" * 50)
    print(f"User Text               : {result['User Text']}")
    print(f"Language                : {result['Language']}")
    print(f"Sentiment Classification: {result['Sentiment Classification']}")
    print("-" * 50)


if __name__ == "__main__":
    print("Type a sentence in Arabic or English (or 'quit' to exit).\n")

    while True:
        user_text = input("Enter your text here: ").strip()
        if user_text.lower() in ("quit", "exit", ""):
            print("Goodbye!")
            break
        result = run_pipeline(user_text)
        print_result(result)
