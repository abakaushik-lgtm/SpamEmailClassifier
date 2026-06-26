import os
import re
import json
import datetime
import subprocess
import string
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from nltk.stem import WordNetLemmatizer

# Set page configuration
st.set_page_config(
    page_title="AI Spam Email Classifier",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Lemmatizer
lemmatizer = WordNetLemmatizer()

# Custom CSS for modern design and theme adaptability
st.markdown(
    """
    <style>
    /* Global Styles */
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4F46E5, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #6B7280;
        margin-bottom: 2rem;
    }
    
    /* Result Cards */
    .result-card {
        padding: 24px;
        border-radius: 12px;
        margin-top: 15px;
        margin-bottom: 25px;
        display: flex;
        align-items: center;
        border-left: 6px solid;
        box-shadow: 0 4px 15px rgba(0,0,0,0.06);
    }
    .spam-card {
        background-color: #FEF2F2 !important;
        border-color: #EF4444 !important;
        color: #991B1B !important;
    }
    .ham-card {
        background-color: #ECFDF5 !important;
        border-color: #10B981 !important;
        color: #065F46 !important;
    }
    .card-icon {
        font-size: 48px;
        margin-right: 20px;
    }
    .card-content h3 {
        margin: 0 0 6px 0 !important;
        font-size: 22px;
        font-weight: bold;
    }
    .card-content p {
        margin: 0 0 12px 0 !important;
        font-size: 14px;
        opacity: 0.9;
    }
    .confidence-bar-bg {
        background-color: rgba(0, 0, 0, 0.08);
        height: 8px;
        border-radius: 4px;
        width: 250px;
        margin-bottom: 6px;
        overflow: hidden;
    }
    .confidence-bar-fill {
        height: 100%;
        border-radius: 4px;
    }
    .spam-fill {
        background-color: #EF4444;
    }
    .ham-fill {
        background-color: #10B981;
    }
    .confidence-text {
        font-size: 13px;
        font-weight: 600;
    }
    
    /* Feature Highlight Container */
    .highlight-box {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 20px;
        margin-top: 20px;
        font-size: 16px;
        line-height: 1.8;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.02);
    }
    
    /* Metric Card Styling */
    .metric-box {
        background-color: #F3F4F6;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #1F2937;
    }
    .metric-label {
        font-size: 12px;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }
    
    /* Dark Theme compatibility overrides */
    @media (prefers-color-scheme: dark) {
        .highlight-box {
            background-color: #1F2937;
            border-color: #374151;
            color: #F9FAFB;
        }
        .metric-box {
            background-color: #1F2937;
            border-color: #374151;
        }
        .metric-value {
            color: #F9FAFB;
        }
        .metric-label {
            color: #9CA3AF;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Helper: HTML Escaping
def html_escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#x27;")

# Helper: Word Highlighting Logic
def get_highlighted_html(text, word_weights):
    # Regex to split by word tokens and non-word sequences (preserving all formatting)
    tokens = re.split(r'(\s+|[^\w\-\'])', text)
    
    highlighted_tokens = []
    for token in tokens:
        if not token:
            continue
        
        # Strip punctuation and convert to lowercase for matching
        clean_token = token.lower().translate(str.maketrans('', '', string.punctuation)).strip()
        if clean_token:
            # Lemmatize
            clean_token = lemmatizer.lemmatize(clean_token)
            
        # Check if the word is in our saved coefficients dictionary
        if clean_token in word_weights:
            weight = word_weights[clean_token]
            escaped_token = html_escape(token)
            # Threshold to avoid highlighting insignificant words
            if weight > 0.2:
                # Spam indicator (light red highlight with dark red text)
                highlighted_tokens.append(
                    f'<span style="background-color: rgba(239, 68, 68, 0.25); border-bottom: 2px solid #EF4444; padding: 2px 4px; border-radius: 4px; font-weight: 500; color: #DC2626;" title="Spam Weight: {weight:.3f}">{escaped_token}</span>'
                )
            elif weight < -0.2:
                # Ham indicator (light green highlight with dark green text)
                highlighted_tokens.append(
                    f'<span style="background-color: rgba(16, 185, 129, 0.25); border-bottom: 2px solid #10B981; padding: 2px 4px; border-radius: 4px; font-weight: 500; color: #059669;" title="Ham Weight: {abs(weight):.3f}">{escaped_token}</span>'
                )
            else:
                highlighted_tokens.append(escaped_token)
        else:
            highlighted_tokens.append(html_escape(token))
            
    return "".join(highlighted_tokens)

def render_spam_card(confidence):
    st.markdown(
        f"""
        <div class="result-card spam-card">
            <div class="card-icon">🚫</div>
            <div class="card-content">
                <h3>Classified as Spam</h3>
                <p>We are highly confident that this message is spam.</p>
                <div class="confidence-bar-bg">
                    <div class="confidence-bar-fill spam-fill" style="width: {confidence * 100}%;"></div>
                </div>
                <span class="confidence-text">Confidence: {confidence * 100:.2f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_ham_card(confidence):
    st.markdown(
        f"""
        <div class="result-card ham-card">
            <div class="card-icon">📩</div>
            <div class="card-content">
                <h3>Classified as Not Spam (Ham)</h3>
                <p>This message looks clean and legitimate.</p>
                <div class="confidence-bar-bg">
                    <div class="confidence-bar-fill ham-fill" style="width: {confidence * 100}%;"></div>
                </div>
                <span class="confidence-text">Confidence: {confidence * 100:.2f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Load / Train trigger check
@st.cache_resource
def check_and_load_models():
    model_path = 'model.pkl'
    vectorizer_path = 'vectorizer.pkl'
    metrics_path = 'model_metrics.json'
    
    if not (os.path.exists(model_path) and os.path.exists(vectorizer_path) and os.path.exists(metrics_path)):
        with st.spinner("Saved models not found. Running training script to fit models..."):
            result = subprocess.run(["python", "train_model.py"], capture_output=True, text=True)
            if result.returncode != 0:
                st.error("Error during model training:")
                st.code(result.stderr)
                st.stop()
                
    # Load best model, vectorizer, and model metrics
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
        
    return model, vectorizer, metrics

# Main pipeline execution
try:
    model, vectorizer, metrics_data = check_and_load_models()
except Exception as e:
    st.error(f"Error loading assets: {e}")
    st.stop()

# Load imports for text preprocessing
from preprocess import preprocess_text

# Initialize session state for prediction history
if 'history' not in st.session_state:
    st.session_state['history'] = []

# Sidebar Section
st.sidebar.markdown("<h2 style='text-align: center;'>🛠️ Control Panel</h2>", unsafe_allow_html=True)
st.sidebar.divider()

# About Project Section
st.sidebar.subheader("About Project")
st.sidebar.info(
    "This AI-powered web application classifies emails and messages as **Spam** or **Not Spam (Ham)**. "
    "It uses advanced Natural Language Processing (NLP) techniques and Machine Learning models. "
    "The application was trained on the SMS Spam Collection dataset."
)

# Dataset Information
st.sidebar.subheader("Dataset Information")
dataset_info = metrics_data['dataset_info']
col_side1, col_side2 = st.sidebar.columns(2)
with col_side1:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-value">{dataset_info['total_samples']}</div>
            <div class="metric-label">Total SMS</div>
        </div>
        """,
        unsafe_allow_html=True
    )
with col_side2:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-value">{dataset_info['spam_count']}</div>
            <div class="metric-label">Spam ({(dataset_info['spam_count'] / dataset_info['total_samples'] * 100):.1f}%)</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.sidebar.write("")

# Best Model Information
st.sidebar.subheader("Active Model")
best_model_name = metrics_data['best_model']
best_model_metrics = metrics_data['metrics'][best_model_name]
st.sidebar.success(f"**Model:** {best_model_name}")
st.sidebar.metric(label="Evaluation Accuracy", value=f"{best_model_metrics['accuracy'] * 100:.2f}%")

st.sidebar.divider()

# Clear History Button
if st.sidebar.button("Clear Prediction History", use_container_width=True):
    st.session_state['history'] = []
    st.sidebar.success("History cleared!")
    st.rerun()


# Main Application Interface
st.markdown("<h1 class='main-title'>📩 Spam Email Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Internship Submission | Real-Time Machine Learning Email Classification & Explainability</p>", unsafe_allow_html=True)

# Tabs
tab_classifier, tab_analytics = st.tabs(["🔍 Classifier Dashboard", "📊 Model Performance & Insights"])

# Tab 1: Classifier
with tab_classifier:
    st.subheader("Interactive Email Classification")
    st.write("Paste the content of an email or message in the text box below to analyze it for spam characteristics.")
    
    # Input Text Area
    user_input = st.text_area(
        label="Email Content:",
        placeholder="Type or paste your email/message here (e.g., 'Congratulations! You won a cash prize. Claim now!')",
        height=200
    )
    
    # Predict button
    col_btn, _ = st.columns([1, 4])
    with col_btn:
        predict_clicked = st.button("Classify Email", type="primary", use_container_width=True)
        
    if predict_clicked:
        if not user_input.strip():
            st.warning("⚠️ Text area is empty! Please paste or write some text before classifying.")
        else:
            with st.spinner("Analyzing message text..."):
                # Preprocess input
                cleaned_text = preprocess_text(user_input)
                
                # Transform to TF-IDF
                vectorized_text = vectorizer.transform([cleaned_text])
                
                # Make prediction
                prediction = model.predict(vectorized_text)[0]
                
                # Calculate probability confidence
                try:
                    prob = model.predict_proba(vectorized_text)[0]
                    confidence = float(prob[prediction])
                except Exception:
                    # Fallback if probability fails
                    confidence = 1.0
                
                # Map labels
                prediction_label = "🚫 Spam" if prediction == 1 else "📩 Not Spam (Ham)"
                
                # Append to prediction history (insert at beginning)
                history_item = {
                    'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'text': user_input,
                    'prediction': prediction_label,
                    'confidence': f"{confidence * 100:.1f}%"
                }
                st.session_state['history'].insert(0, history_item)
                
                # Render results
                st.write("")
                st.subheader("Classification Results")
                
                if prediction == 1:
                    render_spam_card(confidence)
                else:
                    render_ham_card(confidence)
                
                # Highlighted words explanation
                st.subheader("Keywords Influence Explanation")
                st.write(
                    "The text below highlights key terms influencing the classifier. "
                    "Words colored in <span style='color:#DC2626; font-weight:bold;'>red</span> indicate "
                    "spam patterns, whereas words in <span style='color:#059669; font-weight:bold;'>green</span> "
                    "are typical for legitimate (ham) messages. Hover over highlighted words to see their influence weights.",
                    unsafe_allow_html=True
                )
                
                highlighted_html = get_highlighted_html(user_input, metrics_data['word_weights'])
                st.markdown(
                    f'<div class="highlight-box">{highlighted_html}</div>', 
                    unsafe_allow_html=True
                )
                
    # Session History section
    st.divider()
    st.subheader("📜 Session Prediction History")
    if len(st.session_state['history']) == 0:
        st.info("No predictions made yet in this session. Paste a message above and click 'Classify Email' to start.")
    else:
        # Build DataFrame for display
        history_df = pd.DataFrame(st.session_state['history'])
        # Truncate text for easier visualization in table
        history_df['message_preview'] = history_df['text'].apply(lambda x: x[:75] + '...' if len(x) > 75 else x)
        display_df = history_df[['timestamp', 'message_preview', 'prediction', 'confidence']]
        display_df.columns = ['Timestamp', 'Message Preview', 'Classification', 'Confidence Score']
        
        st.dataframe(display_df, use_container_width=True)

# Tab 2: Model Analytics & Insights
with tab_analytics:
    st.subheader("Model Performance Comparison & Dataset Insights")
    st.write(
        "Here you can review the training comparison metrics for the three models: "
        "Naive Bayes, Logistic Regression, and Support Vector Machine. "
        "Additionally, view dataset distribution patterns and vocabulary analytics."
    )
    
    # Model metrics tables
    st.subheader("1. Evaluation Metrics Summary")
    models_metrics = metrics_data['metrics']
    
    comparison_records = []
    for model_name, m_val in models_metrics.items():
        comparison_records.append({
            'Model Name': model_name,
            'Accuracy': f"{m_val['accuracy']*100:.2f}%",
            'Precision': f"{m_val['precision']*100:.2f}%",
            'Recall': f"{m_val['recall']*100:.2f}%",
            'F1-Score': f"{m_val['f1_score']*100:.2f}%",
            'ROC AUC': f"{m_val['roc_curve']['auc']:.3f}"
        })
    st.table(pd.DataFrame(comparison_records))
    
    # Grouped Bar Chart of Model Comparison
    st.write("")
    st.markdown("#### Model Performance Metrics Comparison Chart")
    
    all_models = list(models_metrics.keys())
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    # Extract data for plotting
    plot_data = []
    for m in all_models:
        plot_data.append([
            models_metrics[m]['accuracy'],
            models_metrics[m]['precision'],
            models_metrics[m]['recall'],
            models_metrics[m]['f1_score']
        ])
    plot_data = np.array(plot_data)
    
    x = np.arange(len(metric_names))
    width = 0.25
    
    fig_comp, ax_comp = plt.subplots(figsize=(10, 5))
    colors = ['#4F46E5', '#10B981', '#F59E0B'] # Indigo, Emerald, Amber
    
    for i, m_name in enumerate(all_models):
        ax_comp.bar(x + (i - 1) * width, plot_data[i], width, label=m_name, color=colors[i], alpha=0.85)
        
    ax_comp.set_ylabel('Score Value', fontsize=11, fontweight='bold')
    ax_comp.set_title('Comparison of Evaluation Metrics across Models', fontsize=13, fontweight='bold', pad=15)
    ax_comp.set_xticks(x)
    ax_comp.set_xticklabels(metric_names, fontsize=10, fontweight='bold')
    ax_comp.legend(loc='lower right', frameon=True)
    ax_comp.set_ylim(0, 1.15)
    ax_comp.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Display plot
    st.pyplot(fig_comp)
    
    # Detailed Model Analysis Section
    st.divider()
    st.subheader("2. Deep Dive: Confusion Matrix & ROC Curve")
    st.write("Select a model from the dropdown to view its Confusion Matrix and ROC Curve.")
    
    selected_model_name = st.selectbox("Select Model to Inspect:", all_models, index=all_models.index(best_model_name))
    selected_metrics = models_metrics[selected_model_name]
    
    col_cm, col_roc = st.columns(2)
    
    # Confusion Matrix
    with col_cm:
        st.markdown(f"##### Confusion Matrix: {selected_model_name}")
        cm = np.array(selected_metrics['confusion_matrix'])
        
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4.2))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Ham (Actual)', 'Spam (Actual)'], 
            yticklabels=['Ham (Predicted)', 'Spam (Predicted)'], 
            ax=ax_cm, annot_kws={"size": 12, "weight": "bold"}
        )
        ax_cm.set_title(f'Confusion Matrix Heatmap', fontsize=11, fontweight='bold', pad=10)
        plt.tight_layout()
        st.pyplot(fig_cm)
        
    # ROC Curve
    with col_roc:
        st.markdown(f"##### ROC Curve: {selected_model_name}")
        fpr = selected_metrics['roc_curve']['fpr']
        tpr = selected_metrics['roc_curve']['tpr']
        auc_score = selected_metrics['roc_curve']['auc']
        
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4.2))
        ax_roc.plot(fpr, tpr, color='#4F46E5', lw=2.5, label=f'ROC Curve (AUC = {auc_score:.3f})')
        ax_roc.plot([0, 1], [0, 1], color='grey', lw=1.5, linestyle='--')
        ax_roc.set_xlim([0.0, 1.0])
        ax_roc.set_ylim([0.0, 1.05])
        ax_roc.set_xlabel('False Positive Rate', fontsize=10)
        ax_roc.set_ylabel('True Positive Rate', fontsize=10)
        ax_roc.set_title('Receiver Operating Characteristic (ROC)', fontsize=11, fontweight='bold', pad=10)
        ax_roc.legend(loc="lower right")
        ax_roc.grid(linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_roc)
        
    # Dataset Distribution & Word Frequencies
    st.divider()
    st.subheader("3. Vocabulary & Distribution Insights")
    
    col_dist, col_words = st.columns([1, 2])
    
    with col_dist:
        st.markdown("##### Dataset Class Breakdown")
        sizes = [dataset_info['ham_count'], dataset_info['spam_count']]
        labels = [f"Ham ({sizes[0]})", f"Spam ({sizes[1]})"]
        
        fig_dist, ax_dist = plt.subplots(figsize=(4.5, 4.5))
        ax_dist.pie(
            sizes, labels=labels, autopct='%1.1f%%', startangle=140, 
            colors=['#10B981', '#EF4444'], explode=(0, 0.1),
            textprops={'fontsize': 10, 'weight': 'bold'}
        )
        ax_dist.set_title("Proportion of Spam vs Ham", fontsize=11, fontweight='bold', pad=10)
        plt.tight_layout()
        st.pyplot(fig_dist)
        
    with col_words:
        st.markdown("##### Top 10 Keywords Frequency Analysis")
        word_freq_data = metrics_data['word_frequencies']
        
        # Word selection widget
        word_class = st.radio("Show top terms for class:", ["Spam", "Ham"], horizontal=True)
        
        if word_class == "Spam":
            top_10 = word_freq_data['spam'][:10]
            bar_color = '#EF4444'
        else:
            top_10 = word_freq_data['ham'][:10]
            bar_color = '#10B981'
            
        words = [x['word'] for x in top_10]
        counts = [x['count'] for x in top_10]
        
        fig_words, ax_words = plt.subplots(figsize=(7, 4.2))
        ax_words.barh(words[::-1], counts[::-1], color=bar_color, alpha=0.8)
        ax_words.set_xlabel('Occurrences in Cleaned Text', fontsize=10)
        ax_words.set_title(f'Most Frequent Words in {word_class} Messages', fontsize=11, fontweight='bold', pad=10)
        ax_words.grid(axis='x', linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_words)
