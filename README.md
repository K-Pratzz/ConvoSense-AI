# 🤖 ConvoSense AI

ConvoSense AI is a machine learning-based chatbot system designed to understand user intent and generate human-like responses using a hybrid NLP pipeline.

---

## 🚀 Key Highlights

- Achieved 0.88 accuracy on intent classification
- Built using classical Machine Learning (no deep learning)
- Combined TF-IDF with custom engineered features
- Implemented Optuna for hyperparameter tuning
- Compared multiple models and selected the best
- Designed a response engine with emotion-aware replies
- Deployed using Streamlit with chat-based UI

---

## 🧠 Core Concepts Used

- Text preprocessing & cleaning
- Feature engineering (length, punctuation, urgency, patterns)
- TF-IDF vectorization (unigrams + bigrams)
- Combining sparse + dense features
- Model selection (Logistic Regression, SVM, Random Forest)
- Hyperparameter tuning (Optuna)
- Ensemble learning
- Emotion-aware response generation

---

## ⚠️ Important Learning

Initially, I made a critical mistake by applying scaling and vectorization before splitting the data, which caused data leakage and inflated performance.

I fixed this by:
- First splitting the dataset into train and test
- Then fitting vectorizer and scaler ONLY on training data
- Applying the same transformations on test data

This improved the reliability of my model evaluation.

---

## 📂 Project Structure

ConvoSense-AI/
│
├── data/
├── models/
├── src/
│   ├── predict.py
│   ├── featureEngineering.py
│   ├── responseEngine.py
│   ├── emotion.py
│   └── chatbot.py
│
├── app.py
├── requirements.txt

---

## ⚙️ How to Run

pip install -r requirements.txt  
streamlit run app.py

---

## 🎯 Pipeline Overview

1. User Input
2. Feature Engineering (custom + linguistic)
3. TF-IDF Vectorization
4. Feature Combination (hstack)
5. Model Prediction
6. Response Generation (intent + emotion aware)

---

## 🚀 Future Improvements

- Add confidence score display
- Improve dynamic response generation
- Add conversation memory
- Deploy on cloud (Streamlit Cloud)

---

## 🛠 Tech Stack

Python, Scikit-learn, Pandas, NumPy, Optuna, Streamlit

---

## 📌 Conclusion

This project focuses on building a strong NLP system using classical ML techniques and demonstrates the importance of feature engineering and proper pipeline design.
