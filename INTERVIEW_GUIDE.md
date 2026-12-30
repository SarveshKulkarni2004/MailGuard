# MailGuard – Interview Guide

## 60-second project explanation

“My project is MailGuard, an email spam detection system built using Python and machine learning. I cleaned a labelled email dataset using Pandas and converted email text into numerical features using TF-IDF. I compared four classification algorithms—Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression and Linear SVM—using five-fold cross-validation and F1 score. I also created a Streamlit interface to test new email messages. During testing, I investigated a false positive where a legitimate project-meeting email was classified as spam.”

## Questions and simple answers

**1. What is the aim of your project?**  
To classify an email message as spam or ham (legitimate email).

**2. What is ham?**  
Ham means a normal, legitimate email.

**3. What is spam?**  
Spam is an unwanted or unsolicited email, often promotional or fraudulent.

**4. What type of machine learning did you use?**  
Supervised learning, because the training dataset contains messages with known labels.

**5. Is this classification or regression?**  
Binary classification, because the model predicts one of two classes: spam or ham.

**6. Why did you use Pandas?**  
To read the CSV dataset, remove missing records and duplicates, and prepare the text and labels.

**7. What is TF-IDF?**  
TF-IDF converts words into numbers. It gives higher importance to words that are useful in a document but less common across all documents.

**8. Why can't the model directly understand email text?**  
The machine-learning algorithms need numerical input, so TF-IDF converts the text into numerical features.

**9. Which four algorithms did you compare?**  
Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression and Linear SVM.

**10. Why compare multiple algorithms?**  
To see which algorithm performs better on the same dataset and validation setup.

**11. What is cross-validation?**  
It divides the data into several parts. The model is trained and validated multiple times using different parts, then the F1 scores for the spam class are averaged.

**12. What does five-fold cross-validation mean?**  
The data is divided into five parts. Each part is used once for validation while the other four parts are used for training.

**13. What is F1 score?**  
F1 score is the harmonic mean of precision and recall. It balances the two measures.

**14. Is F1 score the same as accuracy?**  
No. Accuracy is the proportion of all predictions that are correct. F1 combines precision and recall.

**15. What does precision mean in spam detection?**  
Of all emails predicted as spam, precision tells us how many were actually spam.

**16. What does recall mean?**  
Of all actual spam emails, recall tells us how many the model detected.

**17. What is a false positive?**  
A false positive happens when a legitimate email is incorrectly classified as spam.

**18. What false positive did you investigate?**  
During Streamlit testing, I entered a project-meeting email that was legitimate, but the classifier predicted spam. I treated it as a false positive and noted that the model needs testing on more realistic, unseen emails.

**19. Does a high cross-validation score guarantee perfect predictions?**  
No. A model can still make mistakes on new messages, especially when those messages differ from the training data.

**20. What is Streamlit?**  
Streamlit is a Python library used to create a simple interactive web application.

**21. What are the limitations of your project?**  
It can incorrectly classify legitimate emails as spam or miss spam messages. Its performance depends on the training data and the email patterns it has learned.

**22. How could you improve it?**  
Test it on more recent labelled emails, review incorrect predictions, improve the training data and compare model performance again.

## Be accurate about the 0.976 resume result

The original advanced run reported Linear SVM cross-validation F1 = 0.9758, rounded to 0.976. The simple training script in this folder uses a simpler text-only pipeline, so its scores can differ. Do not say this simplified run produced 0.976 unless the actual output confirms it. You can explain that the submitted resume result came from the earlier experiment, and that this folder is a simplified, easier-to-understand implementation of the same project idea.
