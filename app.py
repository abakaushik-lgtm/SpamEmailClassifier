import os
import re
import json
import datetime
import subprocess
import string
import email
from email import policy
import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from nltk.stem import WordNetLemmatizer

# ReportLab imports for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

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
    
    /* Result Cards with low alpha for Dark/Light mode adaptability */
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
        background-color: rgba(239, 68, 68, 0.1) !important;
        border-color: #EF4444 !important;
        color: var(--text-color) !important;
    }
    .ham-card {
        background-color: rgba(16, 185, 129, 0.1) !important;
        border-color: #10B981 !important;
        color: var(--text-color) !important;
    }
    .card-icon {
        font-size: 48px;
        margin-right: 20px;
    }
    .card-content h3 {
        margin: 0 0 6px 0 !important;
        font-size: 22px;
        font-weight: bold;
        color: var(--text-color) !important;
    }
    .card-content p {
        margin: 0 0 12px 0 !important;
        font-size: 14px;
        opacity: 0.9;
        color: var(--text-color) !important;
    }
    .confidence-bar-bg {
        background-color: rgba(0, 0, 0, 0.1);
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
        color: var(--text-color) !important;
    }
    
    /* Feature Highlight Container */
    .highlight-box {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(0, 0, 0, 0.1);
        border-radius: 10px;
        padding: 20px;
        margin-top: 20px;
        font-size: 16px;
        line-height: 1.8;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.02);
        color: var(--text-color) !important;
    }
    
    /* Metric Card Styling */
    .metric-box {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(0, 0, 0, 0.1);
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: var(--text-color) !important;
    }
    .metric-label {
        font-size: 12px;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }
    
    /* Risk Badge styles */
    .risk-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 12px;
        text-transform: uppercase;
        margin-left: 10px;
    }
    .risk-high {
        background-color: rgba(239, 68, 68, 0.2);
        color: #DC2626;
        border: 1px solid #EF4444;
    }
    .risk-medium {
        background-color: rgba(245, 158, 11, 0.2);
        color: #D97706;
        border: 1px solid #F59E0B;
    }
    .risk-low {
        background-color: rgba(16, 185, 129, 0.2);
        color: #059669;
        border: 1px solid #10B981;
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
    tokens = re.split(r'(\s+|[^\w\-\'])', text)
    
    highlighted_tokens = []
    for token in tokens:
        if not token:
            continue
        
        clean_token = token.lower().translate(str.maketrans('', '', string.punctuation)).strip()
        if clean_token:
            clean_token = lemmatizer.lemmatize(clean_token)
            
        if clean_token in word_weights:
            weight = word_weights[clean_token]
            escaped_token = html_escape(token)
            if weight > 0.2:
                highlighted_tokens.append(
                    f'<span style="background-color: rgba(239, 68, 68, 0.25); border-bottom: 2px solid #EF4444; padding: 2px 4px; border-radius: 4px; font-weight: 500; color: #DC2626;" title="Spam Weight: {weight:.3f}">{escaped_token}</span>'
                )
            elif weight < -0.2:
                highlighted_tokens.append(
                    f'<span style="background-color: rgba(16, 185, 129, 0.25); border-bottom: 2px solid #10B981; padding: 2px 4px; border-radius: 4px; font-weight: 500; color: #059669;" title="Ham Weight: {abs(weight):.3f}">{escaped_token}</span>'
                )
            else:
                highlighted_tokens.append(escaped_token)
        else:
            highlighted_tokens.append(html_escape(token))
            
    return "".join(highlighted_tokens)

# Helper: EML file parser
def parse_eml(file_bytes):
    try:
        msg = email.message_from_bytes(file_bytes, policy=policy.default)
        subject = msg.get('subject', '')
        sender = msg.get('from', '')
        
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_disp = str(part.get('Content-Disposition'))
                if content_type == 'text/plain' and 'attachment' not in content_disp:
                    body += part.get_content()
        else:
            body = msg.get_content()
            
        full_content = f"From: {sender}\nSubject: {subject}\n\n{body}"
        return full_content
    except Exception as e:
        return f"Error parsing EML file: {e}"

# Helper: Risk explanations
def get_explanation_text(prediction, risk_score, word_weights, clean_tokens):
    spam_indicators = []
    ham_indicators = []
    for word in clean_tokens:
        if word in word_weights:
            weight = word_weights[word]
            if weight > 0.2:
                spam_indicators.append((word, weight))
            elif weight < -0.2:
                ham_indicators.append((word, weight))
                
    spam_indicators = sorted(list(set(spam_indicators)), key=lambda x: x[1], reverse=True)
    ham_indicators = sorted(list(set(ham_indicators)), key=lambda x: abs(x[1]), reverse=True)
    
    if prediction == 1:
        words_str = ", ".join([f"**'{w}'**" for w, wt in spam_indicators[:5]])
        if spam_indicators:
            explanation = (
                f"This message was classified as **Spam** with a **{risk_score:.1f}%** risk score. "
                f"The decision was heavily influenced by spam-indicative keywords: {words_str}. "
                "These terms represent statistical red flags commonly associated with financial scams, unsolicited marketing, "
                "or phishing templates. The system highly recommends caution."
            )
        else:
            explanation = (
                f"This message was classified as **Spam** with a **{risk_score:.1f}%** risk score. "
                "Although no single word carried extreme weight, the overall distribution of tokens and structure closely "
                "matches spam templates in our database."
            )
        red_flags = [w for w, wt in spam_indicators[:5]]
    else:
        words_str = ", ".join([f"**'{w}'**" for w, wt in ham_indicators[:5]])
        if ham_indicators:
            explanation = (
                f"This message was classified as **Not Spam (Ham)** with a low risk score of **{risk_score:.1f}%**. "
                f"The classification was supported by safe correspondence keywords: {words_str}. "
                "These words typically appear in standard personal, work, or transactional correspondence, indicating a safe message."
            )
        else:
            explanation = (
                f"This message was classified as **Not Spam (Ham)** with a low risk score of **{risk_score:.1f}%**. "
                "The text lacks traditional spam triggers and reflects standard sentence patterns found in legitimate messaging."
            )
        red_flags = [w for w, wt in ham_indicators[:5]]
        
    return explanation, red_flags

# Helper: ReportLab PDF Report generator
def generate_pdf_report(email_text, prediction, confidence, risk_score, red_flags):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    story = []
    styles = getSampleStyleSheet()
    
    # Custom heading styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=22,
        textColor=colors.HexColor('#4F46E5'),
        spaceAfter=15
    )
    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#1F2937'),
        spaceBefore=15,
        spaceAfter=8
    )
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['BodyText'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#374151')
    )
    
    # Document title
    story.append(Paragraph("Spam Email Analysis Report", title_style))
    story.append(Spacer(1, 10))
    
    # Classifications Table
    status_text = "SPAM" if prediction == 1 else "NOT SPAM (HAM)"
    status_color = '#EF4444' if prediction == 1 else '#10B981'
    risk_level = "HIGH" if risk_score > 70 else ("MEDIUM" if risk_score >= 30 else "LOW")
    
    table_data = [
        [Paragraph("<b>Metric</b>", body_style), Paragraph("<b>Analysis Result</b>", body_style)],
        [Paragraph("Classification", body_style), Paragraph(f"<font color='{status_color}'><b>{status_text}</b></font>", body_style)],
        [Paragraph("Spam Risk Score", body_style), Paragraph(f"<b>{risk_score:.1f}%</b>", body_style)],
        [Paragraph("Risk Category", body_style), Paragraph(f"<b>{risk_level} RISK</b>", body_style)],
        [Paragraph("Model Confidence", body_style), Paragraph(f"{confidence*100:.2f}%", body_style)],
        [Paragraph("Analysis Date", body_style), Paragraph(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), body_style)]
    ]
    
    summary_table = Table(table_data, colWidths=[200, 300])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor('#F3F4F6')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E5E7EB')),
    ]))
    
    story.append(summary_table)
    story.append(Spacer(1, 15))
    
    # Red flags
    story.append(Paragraph("Key Predictive Indicators Found", h2_style))
    if red_flags:
        flags_str = ", ".join(red_flags)
        story.append(Paragraph(f"Significant keywords driving this score: <b>{flags_str}</b>", body_style))
    else:
        story.append(Paragraph("No significant classification keywords were detected in the text.", body_style))
        
    story.append(Spacer(1, 15))
    
    # Original text block
    story.append(Paragraph("Analyzed Text Preview", h2_style))
    text_preview = email_text[:1200] + "..." if len(email_text) > 1200 else email_text
    escaped_preview = html_escape(text_preview).replace('\n', '<br/>')
    story.append(Paragraph(f"<i>{escaped_preview}</i>", body_style))
    
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# UI prediction cards
def render_spam_card(confidence, risk_score):
    st.markdown(
        f"""
        <div class="result-card spam-card">
            <div class="card-icon">🚫</div>
            <div class="card-content">
                <h3>Classified as Spam <span class="risk-badge risk-high">High Risk</span></h3>
                <p>We are highly confident that this message is spam.</p>
                <div class="confidence-bar-bg">
                    <div class="confidence-bar-fill spam-fill" style="width: {risk_score}%;"></div>
                </div>
                <span class="confidence-text">Spam Risk Score: {risk_score:.1f}% (Confidence: {confidence * 100:.2f}%)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_ham_card(confidence, risk_score):
    risk_level_class = "risk-low" if risk_score < 30 else "risk-medium"
    risk_level_text = "Low Risk" if risk_score < 30 else "Medium Risk"
    st.markdown(
        f"""
        <div class="result-card ham-card">
            <div class="card-icon">📩</div>
            <div class="card-content">
                <h3>Classified as Not Spam (Ham) <span class="risk-badge {risk_level_class}">{risk_level_text}</span></h3>
                <p>This message looks clean and legitimate.</p>
                <div class="confidence-bar-bg">
                    <div class="confidence-bar-fill ham-fill" style="width: {100 - risk_score}%;"></div>
                </div>
                <span class="confidence-text">Spam Risk Score: {risk_score:.1f}% (Confidence: {confidence * 100:.2f}%)</span>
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

# Load preprocessing
from preprocess import preprocess_text

# Initialize session state variables
if 'history' not in st.session_state:
    st.session_state['history'] = []
if 'input_text' not in st.session_state:
    st.session_state['input_text'] = ""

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
    
    col_dash_left, col_dash_right = st.columns([7, 5])
    
    with col_dash_left:
        st.subheader("Interactive Email Classification")
        st.write("Type or paste an email message, or drag and drop a `.txt` or `.eml` file below.")
        
        # Drag and Drop File Uploader
        uploaded_file = st.file_uploader("📂 Drag & Drop Email File (.txt, .eml)", type=["txt", "eml"])
        
        if uploaded_file is not None:
            file_bytes = uploaded_file.read()
            if uploaded_file.name.endswith('.eml'):
                parsed_content = parse_eml(file_bytes)
            else:
                parsed_content = file_bytes.decode('utf-8', errors='ignore')
                
            if st.session_state['input_text'] != parsed_content:
                st.session_state['input_text'] = parsed_content
                st.rerun()
        
        # Real-time message text input
        user_input = st.text_area(
            label="Email Content (Auto-classifies on typing / file upload):",
            value=st.session_state['input_text'],
            placeholder="Type or paste your email/message here (e.g., 'Congratulations! You won a cash prize. Claim now!')",
            height=200,
            key="input_text_area"
        )
        
        # Sync the manual edit back to session state to prevent override
        if user_input != st.session_state['input_text']:
            st.session_state['input_text'] = user_input
            
        predict_clicked = st.button("Force Classify Email", type="primary", use_container_width=True)
    
    # Predictions and explains section
    with col_dash_right:
        st.subheader("Analysis & Explanations")
        
        if not user_input.strip():
            st.info("💡 Paste a message or drop an email file on the left to view predictions, risk scores, and word highlighting instantly.")
        else:
            # Run prediction pipeline
            cleaned_text = preprocess_text(user_input)
            vectorized_text = vectorizer.transform([cleaned_text])
            prediction = model.predict(vectorized_text)[0]
            
            try:
                prob = model.predict_proba(vectorized_text)[0]
                confidence = float(prob[prediction])
                risk_score = float(prob[1]) * 100  # Probability of spam (class 1)
            except Exception:
                confidence = 1.0
                risk_score = 100.0 if prediction == 1 else 0.0
                
            prediction_label = "🚫 Spam" if prediction == 1 else "📩 Not Spam (Ham)"
            
            # Auto-save to history on button click or first encounter of text
            history_exists = any(h['text'] == user_input for h in st.session_state['history'])
            if not history_exists and (predict_clicked or len(st.session_state['history']) == 0 or st.session_state['history'][0]['text'] != user_input):
                history_item = {
                    'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'text': user_input,
                    'prediction': prediction_label,
                    'confidence': f"{confidence * 100:.1f}%"
                }
                st.session_state['history'].insert(0, history_item)
                
            # Render card
            if prediction == 1:
                render_spam_card(confidence, risk_score)
            else:
                render_ham_card(confidence, risk_score)
                
            # Explain decision text
            explanation_str, red_flag_words = get_explanation_text(
                prediction, risk_score, metrics_data['word_weights'], cleaned_text.split()
            )
            st.markdown(f"**Explainable Insight:** {explanation_str}")
            
            # Highlighted words
            st.write("")
            st.markdown("**Influential Term Highlighting** (red = spam, green = ham):")
            highlighted_html = get_highlighted_html(user_input, metrics_data['word_weights'])
            st.markdown(
                f'<div class="highlight-box">{highlighted_html}</div>', 
                unsafe_allow_html=True
            )
            
            # Download PDF Report button
            pdf_bytes = generate_pdf_report(user_input, prediction, confidence, risk_score, red_flag_words)
            st.write("")
            st.download_button(
                label="📄 Download Prediction PDF Report",
                data=pdf_bytes,
                file_name=f"spam_analysis_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    # Batch Classification Section
    st.divider()
    st.subheader("📂 Batch Classification (CSV)")
    st.write("Upload a CSV file containing multiple messages to classify them in a single batch process.")
    
    batch_file = st.file_uploader("Upload Batch CSV File", type=["csv"], key="batch_uploader")
    if batch_file is not None:
        try:
            df_batch = pd.read_csv(batch_file)
            st.write("CSV File loaded. Columns detected:")
            
            text_column = st.selectbox("Select column containing the email text:", df_batch.columns)
            
            if st.button("Process Batch Classification", type="secondary"):
                with st.spinner("Processing batch rows..."):
                    # Process text column
                    df_batch['Cleaned_Text'] = df_batch[text_column].astype(str).apply(preprocess_text)
                    X_batch = vectorizer.transform(df_batch['Cleaned_Text'])
                    
                    # Predictions
                    predictions = model.predict(X_batch)
                    
                    try:
                        probs = model.predict_proba(X_batch)[:, 1] * 100
                    except Exception:
                        probs = [100.0 if p == 1 else 0.0 for p in predictions]
                        
                    # Add columns
                    df_batch['Prediction'] = ['Spam' if p == 1 else 'Ham' for p in predictions]
                    df_batch['Spam Risk Score (%)'] = np.round(probs, 2)
                    
                    # Drop cleaning column
                    df_batch = df_batch.drop(columns=['Cleaned_Text'])
                    
                    # Batch summary stats
                    total_rows = len(df_batch)
                    spam_detected = sum(predictions)
                    ham_detected = total_rows - spam_detected
                    
                    st.success("Batch processing completed successfully!")
                    
                    # Display metrics
                    col_b1, col_b2, col_b3 = st.columns(3)
                    with col_b1:
                        st.metric("Total Processed", total_rows)
                    with col_b2:
                        st.metric("Spam Detected", f"{spam_detected} ({(spam_detected/total_rows*100):.1f}%)")
                    with col_b3:
                        st.metric("Ham Detected", f"{ham_detected} ({(ham_detected/total_rows*100):.1f}%)")
                        
                    # Visual representation
                    fig_batch, ax_batch = plt.subplots(figsize=(5, 2.5))
                    ax_batch.pie(
                        [ham_detected, spam_detected], 
                        labels=['Ham', 'Spam'], 
                        autopct='%1.1f%%', 
                        colors=['#10B981', '#EF4444'],
                        startangle=90
                    )
                    ax_batch.axis('equal')
                    st.pyplot(fig_batch)
                    
                    # Preview dataframe
                    st.write("Preview of Predictions:")
                    st.dataframe(df_batch.head(20), use_container_width=True)
                    
                    # Export button
                    output_csv = df_batch.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Batch Results CSV",
                        data=output_csv,
                        file_name="batch_spam_results.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"Error loading CSV file: {e}")
            
    # Session History section
    st.divider()
    st.subheader("📜 Session Prediction History")
    if len(st.session_state['history']) == 0:
        st.info("No predictions made yet in this session. Paste a message or upload a file above to start.")
    else:
        history_df = pd.DataFrame(st.session_state['history'])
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
    
    st.write("")
    st.markdown("#### Model Performance Metrics Comparison Chart")
    
    all_models = list(models_metrics.keys())
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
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
    colors = ['#4F46E5', '#10B981', '#F59E0B']
    
    for i, m_name in enumerate(all_models):
        ax_comp.bar(x + (i - 1) * width, plot_data[i], width, label=m_name, color=colors[i], alpha=0.85)
        
    ax_comp.set_ylabel('Score Value', fontsize=11, fontweight='bold')
    ax_comp.set_title('Comparison of Evaluation Metrics across Models', fontsize=13, fontweight='bold', pad=15)
    ax_comp.set_xticks(x)
    ax_comp.set_xticklabels(metric_names, fontsize=10, fontweight='bold')
    ax_comp.legend(loc='lower right', frameon=True)
    ax_comp.set_ylim(0, 1.15)
    ax_comp.grid(axis='y', linestyle='--', alpha=0.3)
    st.pyplot(fig_comp)
    
    st.divider()
    st.subheader("2. Deep Dive: Confusion Matrix & ROC Curve")
    st.write("Select a model from the dropdown to view its Confusion Matrix and ROC Curve.")
    
    selected_model_name = st.selectbox("Select Model to Inspect:", all_models, index=all_models.index(best_model_name))
    selected_metrics = models_metrics[selected_model_name]
    
    col_cm, col_roc = st.columns(2)
    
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
