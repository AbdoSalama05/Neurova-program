import os

import joblib
from Preprocessing_pipeline import clean_arabic_text
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "arabic_model_weights.pkl")
model = joblib.load(_MODEL_PATH)


def predict_arabic_sentiment(text):
    text = clean_arabic_text(text)
    # Predict sentiment
    prediction = model.predict([text])[0]

    return prediction



if __name__ == "__main__":

    text ="التجربةعادي" 


    result = predict_arabic_sentiment(text)

    print("Text:", text)
    print("Sentiment:", result)
