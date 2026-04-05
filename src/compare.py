import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack, csr_matrix
print("Loading data...")

df = pd.read_csv("data/featured_data.csv")

X_text = df["text"]
y = df["label"]

num_cols = [
    "char_len", "word_count", "avg_word_len",
    "upper_ratio", "exclamation_count", "question_count",
    "digit_count", "has_urgent", "has_negative", "has_polite",
    "unique_ratio", "long_word_count", "repeat_char_count", "starts_with_q"
]

X_num = df[num_cols]

tfidf = pickle.load(open("models/vectorizer.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

X_trainRaw, X_testRaw, y_train, y_test = train_test_split(
    df, y, test_size=0.2, random_state=42
)
X_train_numS=scaler.fit_transform(X_trainRaw[num_cols])
X_test_numS=scaler.transform(X_testRaw[num_cols])
X_train_textTFIDF=tfidf.fit_transform(X_trainRaw['text'])
X_test_textTFIDF=tfidf.transform(X_testRaw['text'])

X_train=hstack([X_train_textTFIDF, csr_matrix(X_train_numS)])
X_test=hstack([X_test_textTFIDF, csr_matrix(X_test_numS)])

best_model = pickle.load(open("models/best_model.pkl", "rb"))
ensemble_model = pickle.load(open("models/ensemble_model.pkl", "rb"))

print("Evaluating models...")

preds_best = best_model.predict(X_test)
preds_ensemble = ensemble_model.predict(X_test)

# ACCURACY

acc_best = accuracy_score(y_test, preds_best)
acc_ensemble = accuracy_score(y_test, preds_ensemble)

print("\n--- ACCURACY ---")
print(f"Best Model Accuracy: {acc_best}")
print(f"Ensemble Accuracy: {acc_ensemble}")

# CLASSIFICATION REPORT

print("\n--- BEST MODEL REPORT ---")
print(classification_report(y_test, preds_best))

print("\n--- ENSEMBLE MODEL REPORT ---")
print(classification_report(y_test, preds_ensemble))
# FINAL DECISION

if acc_ensemble > acc_best:
    print("\n✅ Ensemble is better → Use ensemble_model.pkl")
else:
    print("\n✅ Best model is better → Use best_model.pkl")