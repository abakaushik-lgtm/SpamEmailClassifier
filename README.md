# AI-Powered Spam Email Classifier

An interactive, modern web application built with Python, Streamlit, and Scikit-learn that classifies emails and text messages as **Spam** or **Not Spam (Ham)**. This project was developed as a complete machine learning solution, from raw text preprocessing to multi-model training, model evaluation, and an explainable prediction interface.

---

## 🚀 Features

*   **Modern Interactive Dashboard:** A dual-tabbed interface for real-time predictions and deep model analytics.
*   **Multi-Model Training & Automated Selection:** Trains and compares three machine learning classifiers:
    1.  **Support Vector Machine (SVM)** (Active Model)
    2.  **Naive Bayes (MultinomialNB)**
    3.  **Logistic Regression**
    *The system automatically detects and deploys the model with the highest test accuracy.*
*   **Predictive Explainability:** Highlights words in the input text that influenced the prediction (Spam words highlighted in **red/orange**, Ham words in **green**), displaying their influence weights on hover.
*   **Model Performance Analytics:** Interactive Seaborn/Matplotlib visualizations including a performance metric comparison bar chart, Confusion Matrix, and ROC Curve for each trained model.
*   **Dataset Insights:** Visualizes class distributions (Spam vs. Ham percentages) and displays horizontal bar charts showing top keywords found in spam and ham messages.
*   **Prediction Session History:** Keeps a log of classifications made during the current browser session.
*   **Automated Setup:** Automatically downloads the dataset and trains all models on initial app execution if no serialized models are found.

---

## 🛠️ Project Architecture

```mermaid
graph TD
    A[Raw Input Text] --> B[Text Preprocessing]
    B --> B1[Lowercasing]
    B --> B2[Remove Punctuation]
    B --> B3[NLTK Tokenization]
    B --> B4[Stopwords Cleaning]
    B --> B5[NLTK WordNet Lemmatization]
    B --> C[Clean Preprocessed Text]
    C --> D[TF-IDF Vectorization]
    D --> E[Classifier Prediction]
    E --> F[Spam / Ham Prediction Output]
    E --> G[Confidence Score Computation]
    E --> H[Word Weights Highlighting]
    F --> I[Session History Log]
```

---

## 📊 Model Evaluation Results

During the model training pipeline, the classifiers were evaluated on a Stratified 20% testing split of the **SMS Spam Collection** dataset. The performance results are summarized below:

| Classifier Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **98.39%** | **98.44%** | **89.50%** | **93.62%** | **0.994** |
| **Naive Bayes (MultinomialNB)** | **97.31%** | **98.28%** | **81.08%** | **88.89%** | **0.984** |
| **Logistic Regression** | **96.14%** | **96.49%** | **73.83%** | **83.40%** | **0.986** |

*Note: Since the Support Vector Machine model achieved the highest overall Accuracy (98.39%), it was saved as the primary model (`model.pkl`) for active production use.*

---

## 📂 Project Structure

```
Spam-Email-Classifier/
│
├── app.py                # Main Streamlit dashboard application UI
├── train_model.py        # Model training pipeline & metadata exporter
├── preprocess.py         # NLP text preprocessing utility module
│
├── requirements.txt      # Python dependencies list
├── README.md             # Project documentation and guide
│
├── dataset.csv           # Cleaned dataset (Auto-downloaded/cached)
├── model.pkl             # Serialized best model (SVM)
├── vectorizer.pkl        # Serialized TF-IDF Vectorizer
└── model_metrics.json    # Exported evaluation metrics & coefficients
```

---

## ⚙️ Installation & Setup

Follow these simple steps to run this application locally on your machine:

### 1. Clone the Workspace / Navigate to Directory
Open your terminal (PowerShell, Command Prompt, or bash) and navigate to the project directory:
```bash
cd "c:/Users/garvi/Documents/Data Science Projects/Spam Email Classifier"
```

### 2. Install Project Dependencies
Run `pip` to install all the required Python packages:
```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit Web Application
Execute the Streamlit script to start the local development web server:
```bash
streamlit run app.py
```

### 4. Open in Browser
Once the server starts, it will automatically open a browser window. If it does not, open your browser and navigate to:
```
http://localhost:8501
```

*Note: On your very first launch, if `model.pkl` is missing, the application will automatically run the training script, download the dataset, evaluate all models, and write the metadata cache before launching the UI dashboard (takes ~15 seconds).*

---

## 🔮 Future Enhancements

*   **Deep Learning Models:** Integrate LSTM or Bi-LSTM architectures using TensorFlow or PyTorch.
*   **Transformer Models:** Fine-tune pre-trained BERT or DistilBERT models to improve classification performance.
*   **Ensembled Methods:** Build an ensemble classifier combining predictions from SVM, Naive Bayes, and Random Forests.
*   **Live Database Connection:** Connect prediction history to a PostgreSQL or SQLite database to persist history across sessions.
