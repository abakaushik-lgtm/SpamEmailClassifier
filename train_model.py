import os
import json
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
from collections import Counter
import joblib

# Import preprocessing
from preprocess import preprocess_text

DATASET_PATH = "dataset.csv"
DATASET_URL = "https://raw.githubusercontent.com/mohitgupta-1O1/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
METRICS_PATH = "model_metrics.json"

def download_dataset():
    """Downloads the raw SMS Spam Collection CSV if it doesn't exist."""
    if not os.path.exists(DATASET_PATH):
        print("Downloading SMS Spam dataset from raw GitHub source...")
        try:
            # Standard download using urllib
            urllib.request.urlretrieve(DATASET_URL, DATASET_PATH)
            print("Dataset downloaded successfully.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")

def load_and_clean_data():
    """Loads dataset.csv, cleans columns, and saves it. If download fails, creates fallback data."""
    download_dataset()
    
    if os.path.exists(DATASET_PATH):
        try:
            # Kaggle version uses latin-1 encoding
            df = pd.read_csv(DATASET_PATH, encoding='latin-1')
            
            # Keep only the first two columns (v1 = label, v2 = text) and rename them
            if 'v1' in df.columns and 'v2' in df.columns:
                df = df[['v1', 'v2']].copy()
                df.columns = ['label', 'text']
            
            # Map labels cleanly to ham/spam
            df['label'] = df['label'].map({'ham': 'ham', 'spam': 'spam'})
            df = df.dropna(subset=['label', 'text'])
            
            # Save the cleaned dataset back to the same path
            df.to_csv(DATASET_PATH, index=False)
            print(f"Dataset cleaned and saved. Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Failed to parse downloaded CSV: {e}. Generating fallback dataset.")
    
    # Fallback mock dataset if loading fails (e.g. offline)
    print("Creating fallback mock dataset...")
    mock_data = {
        'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam'] * 100,
        'text': [
            "Hey, are we still meeting for lunch today? Let me know.",
            "URGENT! You have won a 1-week free membership in our £100,000 prize draw! Text CLAIM to 81010 now!",
            "Can you call me back when you get a chance? I have a question about the assignment.",
            "Congratulations! You have been selected for a free luxury holiday to Barbados. Call 09061100007 now to claim.",
            "I'm on my way home now, see you in ten minutes.",
            "Free credit! Send a message to 8007 to claim your £500 gift card immediately. Reply STOP to opt out.",
            "What time is the lecture tomorrow morning? Did the professor email the slides?",
            "Get cheap prescription drugs online without doctor consultation. Fast worldwide delivery."
        ] * 100
    }
    df = pd.DataFrame(mock_data)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Mock dataset created. Shape: {df.shape}")
    return df

def downsample_roc_curve(fpr, tpr, num_points=100):
    """Downsamples the ROC curve points to keep the JSON payload compact."""
    if len(fpr) <= num_points:
        return fpr.tolist(), tpr.tolist()
    indices = np.linspace(0, len(fpr) - 1, num_points).astype(int)
    return fpr[indices].tolist(), tpr[indices].tolist()

def extract_word_frequencies(df):
    """Extracts top words frequency lists for spam and ham groups."""
    spam_words = []
    ham_words = []
    
    for idx, row in df.iterrows():
        processed = preprocess_text(row['text'])
        words = processed.split()
        if row['label'] == 'spam':
            spam_words.extend(words)
        else:
            ham_words.extend(words)
            
    spam_freq = Counter(spam_words).most_common(20)
    ham_freq = Counter(ham_words).most_common(20)
    
    # Convert to list of dicts for JSON serialization
    return {
        'spam': [{'word': w, 'count': c} for w, c in spam_freq],
        'ham': [{'word': w, 'count': c} for w, c in ham_freq]
    }

def main():
    print("Starting ML Model Training Pipeline...")
    
    # 1. Load and clean data
    df = load_and_clean_data()
    
    # Calculate dataset distributions
    label_counts = df['label'].value_counts().to_dict()
    total_records = len(df)
    
    # 2. Preprocess text data
    print("Preprocessing text data...")
    df['cleaned_text'] = df['text'].apply(preprocess_text)
    
    # Extract word frequencies for visualization
    print("Extracting word frequencies...")
    word_freq = extract_word_frequencies(df)
    
    # 3. Vectorize text using TF-IDF
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['label'].map({'ham': 0, 'spam': 1}).values
    
    # 4. Train-Test Split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Define models
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Support Vector Machine': SVC(kernel='linear', probability=True, random_state=42)
    }
    
    metrics_summary = {}
    trained_models = {}
    
    # 5. Train & Evaluate each model
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Probabilities for ROC curve (class 1)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        fpr_ds, tpr_ds = downsample_roc_curve(fpr, tpr)
        
        metrics_summary[name] = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': cm,
            'roc_curve': {
                'fpr': fpr_ds,
                'tpr': tpr_ds,
                'auc': float(roc_auc)
            }
        }
        print(f"{name} -> Accuracy: {accuracy:.4f}, F1-Score: {f1:.4f}")
        
    # 6. Select the best model (based on accuracy)
    best_model_name = max(metrics_summary, key=lambda k: metrics_summary[k]['accuracy'])
    best_model = trained_models[best_model_name]
    
    print(f"\nBest Model Selected: {best_model_name} with Accuracy: {metrics_summary[best_model_name]['accuracy']:.4f}")
    
    # 7. Extract word weights for prediction highlighting using Logistic Regression (highly interpretable coefficients)
    # Fit a standard Logistic Regression on the whole training set if it is not already trained,
    # or just extract the coefficients from the trained Logistic Regression model.
    lr_model = trained_models['Logistic Regression']
    coefs = lr_model.coef_[0]
    feature_names = vectorizer.get_feature_names_out()
    
    # Store word-weight pairs for highlighting.
    # Positive weights point to Spam, negative weights point to Ham.
    word_weights = {word: float(coef) for word, coef in zip(feature_names, coefs) if abs(coef) > 0.1}
    
    # 8. Save artifacts
    print("Saving model and vectorizer...")
    joblib.dump(best_model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    
    # Save metrics metadata to JSON
    metadata = {
        'best_model': best_model_name,
        'dataset_info': {
            'total_samples': total_records,
            'spam_count': int(label_counts.get('spam', 0)),
            'ham_count': int(label_counts.get('ham', 0))
        },
        'metrics': metrics_summary,
        'word_frequencies': word_freq,
        'word_weights': word_weights
    }
    
    with open(METRICS_PATH, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Metrics saved to {METRICS_PATH}.")
    print("Training process completed successfully.")

if __name__ == "__main__":
    main()
