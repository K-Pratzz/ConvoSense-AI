import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix,accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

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

# Scale numeric features
scaler = StandardScaler()
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
from scipy.sparse import csr_matrix

X_trainRaw, X_testRaw, y_train, y_test = train_test_split(
    df, y, test_size=0.2, random_state=42
)
X_train_numS=scaler.fit_transform(X_trainRaw[num_cols])
X_test_numS=scaler.transform(X_testRaw[num_cols])
X_train_textTFIDF=tfidf.fit_transform(X_trainRaw['text'])
X_test_textTFIDF=tfidf.transform(X_testRaw['text'])

X_train=hstack([X_train_textTFIDF, csr_matrix(X_train_numS)])
X_test=hstack([X_test_textTFIDF, csr_matrix(X_test_numS)])

model = LogisticRegression(max_iter=300)
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

print(f"Accuracy: {acc}")

pickle.dump(model, open("models/model.pkl", "wb"))
pickle.dump(tfidf, open("models/vectorizer.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))

print("Done ✅")

print("\nClassification Report:\n")
print(classification_report(y_test, preds))

cm = confusion_matrix(y_test, preds)

plt.figure(figsize=(10,7))
sns.heatmap(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.show()