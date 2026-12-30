
# MailGuard - Email Spam Detection

import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer
)


# 1. Load dataset
data = pd.read_csv("data/email.csv")

# 2. Clean dataset
data = data.dropna(subset=["text", "label"])

data["label"] = data["label"].str.lower().str.strip()

data = data[data["label"].isin(["ham", "spam"])]

data = data.drop_duplicates(subset=["text"])

print("Total emails:", len(data))
print("\nEmail distribution:")
print(data["label"].value_counts())


# 3. Separate input and output
X = data["text"].astype(str)
y = data["label"]


# 4. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Define four ML algorithms
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Complement Naive Bayes": ComplementNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1500,
        random_state=42
    ),
    "Linear SVM": LinearSVC(
        max_iter=10000,
        random_state=42
    )
}


# 6. Cross-validation
folds = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

spam_f1 = make_scorer(
    f1_score,
    pos_label="spam"
)

results = []
best_score = -1
best_model = None
best_name = ""

for name, algorithm in models.items():

    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000)),
        ("classifier", algorithm)
    ])

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=folds,
        scoring=spam_f1
    )

    average_score = scores.mean()

    print(name, "F1:", round(average_score, 4))

    results.append({
        "Model": name,
        "CV F1": average_score
    })

    if average_score > best_score:
        best_score = average_score
        best_model = model
        best_name = name


# 7. Train the best model
best_model.fit(X_train, y_train)


# 8. Test the model
predictions = best_model.predict(X_test)

print("\nBest model:", best_name)
print("Cross-validation F1:", round(best_score, 4))

print("\nTest accuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification report:")
print(classification_report(y_test, predictions))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))


# 9. Save model and results
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/spam_model.joblib")

pd.DataFrame(results).to_csv(
    "models/model_results.csv",
    index=False
)

print("\nModel saved successfully!")
