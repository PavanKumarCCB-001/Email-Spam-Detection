import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import math
import joblib

from preprocessor.preprocess import TextPreprocessor

class SpamPredictor:
    def __init__(self):
        self.model = joblib.load("models/spam_classifier.pkl")
        self.vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        self.preprocessor = TextPreprocessor()

    def predict(self, text: str):
        cleaned = self.preprocessor.clean_text(text)

        vector = self.vectorizer.transform([cleaned])

        prediction = self.model.predict(vector)[0]

        probabilities = self.model.predict_proba(vector)[0]

        confidence = round(max(probabilities) * 100, 2)

        return {
    "label": "SPAM" if prediction == 1 else "HAM",
    "confidence": confidence,
}


if __name__ == "__main__":

    predictor = SpamPredictor()

    msg = input("Enter message: ")

    result = predictor.predict(msg)

    print(result)