# MailGuard – Email Spam Detection

A beginner-friendly Python machine-learning project that classifies emails as **spam** or **ham** (legitimate email). It uses Pandas, TF-IDF, four classifiers, five-fold cross-validation and a small Streamlit app.

## How this matches the submitted resume

- Compares four classifiers using five-fold cross-validation.
- Reports the average F1 score for each classifier and saves the comparison table.
- Includes Linear SVM among the four classifiers.
- Provides a Streamlit page for testing new email messages.
- Documents the observed false positive: a legitimate project-meeting email was flagged as spam during testing.

**Important:** The previously observed Linear SVM cross-validation F1 of 0.9758 (rounded to 0.976) came from the earlier advanced pipeline and its dataset/preprocessing. This simpler pipeline may produce a different score. Do not claim that this new run reproduced 0.976 unless its output actually shows that result. The resume statement can be explained using the original run; keep its output/metrics as evidence if available.

## Dataset

The project expects `data/emails.csv` with two columns:

```csv
text,label
"Please attend the project meeting tomorrow",ham
"You have won a prize, claim now",spam
```

Use the real cleaned dataset from the earlier MailGuard project. Copy its `data/emails.csv` into this project's `data` folder. Do not use only the two example rows above for training.

## Run on Windows PowerShell

Open PowerShell in the `MailGuard_Resume_Version` folder.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy the real `emails.csv` into `data` and train:

```powershell
.\.venv\Scripts\python.exe train.py
```

Start the Streamlit application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address shown in the terminal, usually `http://localhost:8501`.

## What the training script does

1. Reads the labelled CSV file.
2. Removes rows with missing text or labels and removes duplicate messages.
3. Uses TF-IDF to convert words into numerical features.
4. Compares Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression and Linear SVM.
5. Uses five-fold stratified cross-validation and compares the average spam-class F1 score.
6. Trains the model with the highest average cross-validation F1 score on the full cleaned dataset.
7. Saves the model and model comparison table.

## False-positive investigation

A false positive means a legitimate email is incorrectly predicted as spam. During testing of the earlier MailGuard model, a project-meeting email was classified as spam. This was recorded as a model limitation and a reason to test with realistic, unseen emails. The result can vary between model versions and training runs.

## Important evaluation note

The cross-validation F1 score is not accuracy. It is the average F1 score across five validation folds. This project calculates F1 for the `spam` class, matching the positive class used in the earlier experiment. If asked about the exact resume score of 0.976, explain that it was the Linear SVM result from the earlier run and show the original training output if requested.
