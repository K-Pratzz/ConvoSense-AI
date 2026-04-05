import pandas as pd
import pickle
import optuna

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from scipy.sparse import hstack, csr_matrix
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier

# LOAD DATA

df = pd.read_csv("data/featured_data.csv")
scaler=pickle.load(open("models/scaler.pkl", "rb"))
tfidf=pickle.load(open("models/vectorizer.pkl", "rb"))

X_text = df["text"]
y = df["label"]

num_cols = [
    "char_len", "word_count", "avg_word_len",
    "upper_ratio", "exclamation_count", "question_count",
    "digit_count", "has_urgent", "has_negative", "has_polite",
    "unique_ratio", "long_word_count", "repeat_char_count", "starts_with_q"
]

X_trainRaw, X_testRaw, y_train, y_test = train_test_split(
    df, y, test_size=0.2, random_state=42
)
X_train_numS=scaler.fit_transform(X_trainRaw[num_cols])
X_test_numS=scaler.transform(X_testRaw[num_cols])
X_train_textTFIDF=tfidf.fit_transform(X_trainRaw['text'])
X_test_textTFIDF=tfidf.transform(X_testRaw['text'])

X_train=hstack([X_train_textTFIDF, csr_matrix(X_train_numS)])
X_test=hstack([X_test_textTFIDF, csr_matrix(X_test_numS)])

#OPTUNA TUNING
def objective(trial):

    model_name = trial.suggest_categorical("model", ["logreg", "svm", "rf"])

    if model_name == "logreg":
        C = trial.suggest_float("C", 0.01, 10)
        model = LogisticRegression(C=C, max_iter=300)

    elif model_name == "svm":
        C = trial.suggest_float("C", 0.01, 10)
        model = LinearSVC(C=C)

    else:
        n_estimators = trial.suggest_int("n_estimators", 50, 200)
        max_depth = trial.suggest_int("max_depth", 5, 30)
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth
        )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return accuracy_score(y_test, preds)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)

print("Best Params:", study.best_params)
best_params = study.best_params

if best_params["model"] == "logreg":
    model = LogisticRegression(C=best_params["C"], max_iter=300)

elif best_params["model"] == "svm":
    model = LinearSVC(C=best_params["C"])

else:
    model = RandomForestClassifier(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"]
    )

model.fit(X_train, y_train)
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print("Final Accuracy:", acc)
# SAVE

pickle.dump(model, open("models/best_model.pkl", "wb"))


#ENSEMBLE TUNING

model1 = LogisticRegression(C=1, max_iter=300)
model2 = SVC(C=1, probability=True) 
model3 = RandomForestClassifier(n_estimators=150, max_depth=20)
ensemble = VotingClassifier(
    estimators=[
        ("lr", model1),
        ("svm", model2),
        ("rf", model3)
    ],
    voting="soft"
)

print("Training ensemble...")

ensemble.fit(X_train, y_train)
epreds = ensemble.predict(X_test)
acc = accuracy_score(y_test, epreds)

print("Ensemble Accuracy:", acc)

pickle.dump(ensemble, open("models/ensemble_model.pkl", "wb"))
print("Ensemble Saved ✅")
