# 📩 Spam Message Detector

A machine learning application that classifies text messages as **Spam** or **Ham** using **TF-IDF Vectorization** and **Logistic Regression**.

The trained machine learning pipeline is integrated into a **Streamlit web application**, allowing users to enter a message and receive a real-time prediction with the probability of Spam and Ham.

## 🎥 Demo Video

[▶ Watch the Demo](https://github.com/user-attachments/assets/d8627969-7085-43ce-bcfd-507d8a725bfe)

## 🌐 Live Demo

🔗 **Try the Application Here:**

https://syntecxapp-spam-detector.streamlit.app/

## 🚀 Project Overview

Spam messages are unwanted messages that may contain advertisements, scams, fraudulent offers, or other unsolicited content.

This project uses Natural Language Processing (NLP) and Machine Learning to automatically classify messages into two categories:

* **Ham (0):** Legitimate/normal message
* **Spam (1):** Unwanted or suspicious message

The project follows this workflow:

```text
Raw Message
     ↓
Text Preprocessing
     ↓
TF-IDF Vectorization
     ↓
Logistic Regression
     ↓
Spam / Ham Prediction
```

## 🎯 Objectives

The main objectives of this project are to:

* Load and preprocess a labeled spam/ham dataset
* Clean and normalize text data
* Convert text into numerical features using TF-IDF
* Train a Logistic Regression classifier
* Evaluate the model using precision, recall, and F1-score
* Compare Logistic Regression with Multinomial Naive Bayes
* Save the trained TF-IDF + Logistic Regression pipeline
* Build a Streamlit application for real-time predictions

## 📊 Dataset

The project uses a labeled SMS spam dataset containing two classes:

| Label | Meaning |
| ----- | ------- |
| `0`   | Ham     |
| `1`   | Spam    |

The dataset contains both legitimate messages and spam messages that allow the model to learn patterns associated with each class.

The test set used in this project contained:

* **966 Ham messages**
* **149 Spam messages**
* **1,115 total test messages**

## 🧹 Text Preprocessing

Before training the model, the messages are cleaned to make the text more consistent.

The preprocessing includes:

1. Converting text to lowercase
2. Removing URLs
3. Removing email addresses
4. Removing unnecessary symbols
5. Removing extra whitespace

Example:

```text
Original:
"CONGRATULATIONS!!! You won $1000. Claim at www.example.com"

After preprocessing:
"congratulations you won claim at"
```

The cleaned text is then passed to the TF-IDF vectorizer.

## 🔢 TF-IDF Vectorization

Machine learning models cannot directly understand raw text.

TF-IDF converts text into numerical feature vectors.

The project uses:

```text
max_features = 5000
ngram_range = (1, 2)
min_df = 2
sublinear_tf = True
```

### N-grams

The `(1, 2)` setting allows the vectorizer to use:

* Individual words (unigrams)
* Two-word combinations (bigrams)

For example:

```text
"free prize"
```

can produce:

```text
free
prize
free prize
```

This helps the model learn useful combinations of words that may be associated with spam.

## 🤖 Machine Learning Models

Two classification approaches were evaluated.

### 1. Logistic Regression

Pipeline:

```text
TF-IDF → Logistic Regression
```

### 2. Multinomial Naive Bayes

Pipeline:

```text
TF-IDF → Multinomial Naive Bayes
```

Multinomial Naive Bayes was selected instead of Gaussian Naive Bayes because TF-IDF produces sparse text features, which are naturally supported by Multinomial Naive Bayes.

## 📈 Model Comparison

### Logistic Regression

| Metric    | Ham | Spam |
| --------- | --: | ---: |
| Precision | 99% |  93% |
| Recall    | 99% |  93% |
| F1-score  | 99% |  93% |

**Accuracy: 98.12%**

**Spam F1-score: 92.98%**

Confusion matrix:

```text
[[955  11]
 [ 10 139]]
```

### Multinomial Naive Bayes

| Metric    |  Ham | Spam |
| --------- | ---: | ---: |
| Precision |  97% | 100% |
| Recall    | 100% |  77% |
| F1-score  |  98% |  87% |

**Accuracy: 96.95%**

**Spam F1-score: 87.12%**

Confusion matrix:

```text
[[966   0]
 [ 34 115]]
```

## 🏆 Final Model

**Logistic Regression** was selected as the final model.

Although Multinomial Naive Bayes achieved **100% Spam precision**, its Spam recall was only **77%**, meaning it missed 34 of the 149 Spam messages in the test set.

Logistic Regression achieved:

* **98.12% accuracy**
* **93% Spam precision**
* **93% Spam recall**
* **92.98% Spam F1-score**

Therefore, Logistic Regression provided a better balance between precision and recall for the Spam class.

## 💾 Model Pipeline

The final model is saved as a single pipeline:

```text
TF-IDF Vectorizer
       +
Logistic Regression
```

Saved file:

```text
spam_classifier_pipeline.pkl
```

Saving the complete pipeline ensures that the same TF-IDF configuration used during training is also used when making predictions.

## 🌐 Streamlit Application

The project includes a Streamlit web application.

The user can:

1. Enter a message
2. Click **Detect Message**
3. Receive a Spam/Ham prediction
4. View the Spam probability
5. View the Ham probability

Example:

```text
Input:
Congratulations! You won a free prize. Claim now!

Output:
🚨 SPAM MESSAGE

Spam Probability: 98%
Ham Probability: 2%
```

## 📁 Project Structure

```text
spam-classifier/
│
├── app.py
├── spam_classifier_pipeline.pkl
├── requirements.txt
├── README.md
│
└── notebooks/
    └── spam_classifier.ipynb
```

## ⚙️ Installation

Clone the repository:

```bash
git clone <your-github-repository-url>
```

Move into the project directory:

```bash
cd spam-classifier
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Streamlit App

Run:

```bash
streamlit run app.py
```

The application will open in your browser.

Usually, the local application is available at:

```text
http://localhost:8501
```

## 📦 Requirements

The main dependencies are:

```text
streamlit
scikit-learn
pandas
joblib
```

## 🔮 Example Messages

### Ham

```text
Hey, are we still meeting for lunch today?
```

```text
Can you send me the assignment?
```

```text
I'll be home at 6 pm.
```

### Spam

```text
Congratulations! You have won a free prize. Claim now!
```

```text
URGENT! You have been selected to receive a cash reward.
```

```text
You are the lucky winner! Click here to claim your reward.
```

## 🧠 Key Concepts Learned

This project demonstrates several important machine learning and NLP concepts:

* Text preprocessing
* Tokenization
* TF-IDF
* N-grams
* Sparse feature representations
* Logistic Regression
* Naive Bayes
* Classification
* Precision
* Recall
* F1-score
* Confusion matrix
* Model pipelines
* Model persistence with Joblib
* Streamlit deployment

## ⚠️ Limitations

The model is trained on an SMS spam dataset, so its performance may differ when used on other types of messages such as:

* Business emails
* Social media messages
* Modern phishing messages
* Highly obfuscated spam
* Messages containing images or attachments

A high test score does not guarantee that every new message will be classified correctly.

## 🔄 Future Improvements

Possible improvements include:

* Add more recent spam/phishing examples
* Test additional ML algorithms
* Perform hyperparameter tuning
* Handle class imbalance
* Add cross-validation
* Add a confidence threshold
* Create a prediction history
* Add a batch CSV prediction feature
* Deploy the application online
* Add explainability to show important words/features

## 👨‍💻 Author

**Abdul Hanan**

AI/ML Engineer | WordPress Developer

---

### ⭐ Project Summary

This project demonstrates a complete NLP machine learning workflow:

```text
Dataset
   ↓
Text Cleaning
   ↓
Train/Test Split
   ↓
TF-IDF
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Pipeline Saving
   ↓
Streamlit Application
   ↓
Real-Time Spam Detection
```

**Final Model:** TF-IDF + Logistic Regression
**Test Accuracy:** 98.12%
**Spam F1-score:** 92.98%
