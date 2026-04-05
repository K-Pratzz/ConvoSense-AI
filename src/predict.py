import pickle
import pandas as pd
from scipy.sparse import hstack, csr_matrix

from src.featureEngineering import create_features

# =========================
# LOAD SAVED COMPONENTS
# =========================
model = pickle.load(open("models/best_model.pkl", "rb"))
tfidf = pickle.load(open("models/vectorizer.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# SAME NUMERIC FEATURES (IMPORTANT)
num_cols = [
    "char_len", "word_count", "avg_word_len",
    "upper_ratio", "exclamation_count", "question_count",
    "digit_count", "has_urgent", "has_negative", "has_polite",
    "unique_ratio", "long_word_count", "repeat_char_count", "starts_with_q"
]

# =========================
# MAIN FUNCTION
# =========================
def predict_intent(text):

    # Create dataframe
    df = pd.DataFrame({"text": [text]})

    # Apply feature engineering
    df = create_features(df)

    # Numeric features
    X_num = df[num_cols]
    X_num_scaled = scaler.transform(X_num)

    # Text vectorization
    X_tfidf = tfidf.transform(df["text"])

    # Combine
    X_final = hstack([X_tfidf, csr_matrix(X_num_scaled)])

    # Predict
    pred = model.predict(X_final)[0]

    return pred


# =========================
# TEST RUN
# =========================
if __name__ == "__main__":
    test = "I lost my card, what should I do?"
    print("Predicted Intent:", predict_intent(test))