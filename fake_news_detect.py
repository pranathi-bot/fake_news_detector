# Fake News Detection Project

# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 2. Load Dataset
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")
print("Fake news records:", len(fake))
print("Real news records:", len(true))

# 3. Add Labels
fake["label"] = 0
true["label"] = 1

# 4. Combine Datasets
data = pd.concat([fake, true])
data = data.sample(frac=1).reset_index(drop=True)
data = data.sample(10000)
print("Total dataset size:", len(data))

# 5. Prepare Input Text
data["content"] = data["title"] + " " + data["text"]
X = data["content"]
y = data["label"]

# 6. Convert Text to Numbers (TF-IDF)
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

# 7. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train Models

# Naive Bayes
nb = MultinomialNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)

svm = SVC()
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# 9. Print Accuracy Results
print("\nModel Accuracy Results")
print("----------------------")
print("Naive Bayes Accuracy:", nb_acc)
print("SVM Accuracy:", svm_acc)
print("Random Forest Accuracy:", rf_acc)

# 10. Visualization
models = ["Naive Bayes", "SVM", "Random Forest"]
accuracies = [nb_acc, svm_acc, rf_acc]
plt.bar(models, accuracies)
plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.title("Fake News Detection Model Comparison")
plt.show()

# 11. User Input Prediction
print("\nFake News Prediction System")
user_news = input("Enter news text: ")
news_vector = vectorizer.transform([user_news])
prediction = rf.predict(news_vector)
if prediction[0] == 0:
    print("Prediction: Fake News")
else:
    print("Prediction: Real News")