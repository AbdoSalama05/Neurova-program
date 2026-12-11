import os

import joblib
from Preprocessing_pipeline import clean_english_text
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "english_model_weights.pkl")
model = joblib.load(_MODEL_PATH)

def predict_english_sentiment(text):
    text = clean_english_text(text)
    
    # Predict sentiment
    prediction = model.predict([text])[0]

    return prediction



if __name__ == "__main__":

    text ="the app is bad"


    result = predict_english_sentiment(text)

    print("Text:", text)
    print("Sentiment:", result)
