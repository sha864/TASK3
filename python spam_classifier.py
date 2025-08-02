"""
📨 SMS Spam Classifier
Author: [Your Name]
Description:
This script loads a dataset of SMS messages and classifies them as Spam or Not Spam.
It uses CountVectorizer and a Naive Bayes classifier. Accuracy and predictions are shown at the end.
"""

import pandas as pd
import re
import nltk
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
from nltk.corpus import stopwords
import joblib

# Download stopwords
nltk.download('stopwords')

# 🔹 Load Dataset (CSV from UCI or Kaggle)
# Make sure your CSV file has 'label' (ham/spam) and 'message' columns
df = pd.read_csv("spam.csv", encoding="latin-1")[['v1', 'v2']]
df.columns = ['label', 'message']

# 🔹 Clean text
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # remove punctuation
    words = text.split()
    stop_words = set(stopwords.words("english"))
    filtered = [w for w in words if w not in stop_words]
    return " ".join(filtered)

df['cleaned'] = df['message'].apply(clean_text)

# 🔹 Encode labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 🔹 Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label'], test_size=0.2, random_state=42)

# 🔹 Vectorize text
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 🔹 Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 🔹 Predict
y_pred = model.predict(X_test_vec)

# 🔹 Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {round(accuracy * 100, 2)}%")

# 🔹 Sample predictions
print("\n📋 Sample Predictions:")
for i in range(5):
    print(f"Message: {X_test.iloc[i]}")
    print(f"Prediction: {'Spam' if y_pred[i] else 'Not Spam'}\n")

# 🔹 Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d',
            xticklabels=['Not Spam', 'Spam'],
            yticklabels=['Not Spam', 'Spam'])
plt.title("📊 Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 🔹 Save model and vectorizer
joblib.dump(model, 'spam_model.pkl')
joblib.dump(vectorizer, 'spam_vectorizer.pkl')
