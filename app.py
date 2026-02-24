import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
from io import BytesIO
import base64

from preprocessing import preprocess_text
from feature_engineering import vectorize_texts
from scoring import compute_similarity_scores, weighted_score
from skill_analysis import extract_skills, skill_matching
from utils import extract_text_from_file
from model_training import simulate_training

# Set page config
st.set_page_config(page_title="AI-Powered Resume Intelligence", layout="wide", page_icon="📄")

# Custom CSS for aesthetic
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: white;
}
.stApp {
    background: transparent;
}
.css-1d391kg {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(10px);
    border-radius: 15px;
    padding: 20px;
    margin: 10px 0;
}
.stTextInput, .stTextArea, .stFileUploader {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 10px;
}
.stButton>button {
    background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
    color: white;
    border-radius: 10px;
    border: none;
}
.stProgress > div > div > div > div {
    background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'resumes_df' not in st.session_state:
    st.session_state.resumes_df = pd.DataFrame(columns=['filename', 'raw_text', 'processed_text', 'skills'])
if 'jd_text' not in st.session_state:
    st.session_state.jd_text = ''
if 'jd_processed' not in st.session_state:
    st.session_state.jd_processed = ''
if 'jd_skills' not in st.session_state:
    st.session_state.jd_skills = []
if 'rankings' not in st.session_state:
    st.session_state.rankings = pd.DataFrame()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Upload Resumes", "Enter Job Description", "View Rankings", "Skill Gap Analysis", "Analytics Dashboard"])

# Functions
def process_resumes(files):
    data = []
    for file in files:
        raw_text = extract_text_from_file(file)
        processed_text = preprocess_text(raw_text)
        skills = extract_skills(processed_text)
        data.append({'filename': file.name, 'raw_text': raw_text, 'processed_text': processed_text, 'skills': skills})
    df = pd.DataFrame(data)
    st.session_state.resumes_df = df
    st.success("Resumes processed successfully!")

def process_jd(jd):
    st.session_state.jd_text = jd
    st.session_state.jd_processed = preprocess_text(jd)
    st.session_state.jd_skills = extract_skills(st.session_state.jd_processed)
    st.success("Job description processed!")

def compute_rankings():
    if st.session_state.resumes_df.empty or not st.session_state.jd_processed:
        st.error("Please upload resumes and enter job description first.")
        return
    processed_texts = st.session_state.resumes_df['processed_text'].tolist()
    resume_vectors, jd_vector, _ = vectorize_texts(processed_texts, st.session_state.jd_processed)
    similarity_scores = compute_similarity_scores(resume_vectors, jd_vector)
    rankings = []
    for i, row in st.session_state.resumes_df.iterrows():
        matched, missing, extra, match_percent = skill_matching(row['skills'], st.session_state.jd_skills)
        final_score = weighted_score(similarity_scores[i], match_percent)
        rankings.append({
            'filename': row['filename'],
            'similarity_score': similarity_scores[i],
            'skill_match_percent': match_percent,
            'final_score': final_score,
            'matched_skills': list(matched),
            'missing_skills': list(missing),
            'extra_skills': list(extra)
        })
    rankings_df = pd.DataFrame(rankings).sort_values('final_score', ascending=False)
    st.session_state.rankings = rankings_df

# Pages
if page == "Upload Resumes":
    st.title("Upload Resumes")
    uploaded_files = st.file_uploader("Choose resume files", accept_multiple_files=True, type=['pdf', 'docx', 'txt'])
    if st.button("Process Resumes") and uploaded_files:
        process_resumes(uploaded_files)
    if not st.session_state.resumes_df.empty:
        st.subheader("Processed Resumes")
        st.dataframe(st.session_state.resumes_df[['filename', 'skills']])

elif page == "Enter Job Description":
    st.title("Enter Job Description")
    jd_input = st.text_area("Paste the job description here", height=200)
    if st.button("Process Job Description") and jd_input:
        process_jd(jd_input)
    if st.session_state.jd_text:
        st.subheader("Extracted Skills from JD")
        st.write(st.session_state.jd_skills)

elif page == "View Rankings":
    st.title("Candidate Rankings")
    if st.button("Compute Rankings"):
        compute_rankings()
    if not st.session_state.rankings.empty:
        st.subheader("Top 5 Candidates")
        top5 = st.session_state.rankings.head(5)
        for i, row in top5.iterrows():
            color = "green" if row['final_score'] > 70 else "yellow" if row['final_score'] > 40 else "red"
            st.markdown(f"<div style='background: rgba(255,255,255,0.1); padding: 10px; border-radius: 10px; margin: 5px 0;'><h4 style='color: {color};'>{row['filename']}</h4><p>Score: {row['final_score']:.2f}</p></div>", unsafe_allow_html=True)
        st.subheader("Full Rankings")
        st.dataframe(st.session_state.rankings)
        # Download
        csv = st.session_state.rankings.to_csv(index=False)
        st.download_button("Download Rankings as CSV", csv, "rankings.csv", "text/csv")

elif page == "Skill Gap Analysis":
    st.title("Skill Gap Analysis")
    if not st.session_state.rankings.empty:
        for i, row in st.session_state.rankings.iterrows():
            st.subheader(f"{row['filename']}")
            st.write(f"Matched Skills: {', '.join(row['matched_skills'])}")
            st.write(f"Missing Skills: {', '.join(row['missing_skills'])}")
            st.write(f"Extra Skills: {', '.join(row['extra_skills'])}")
            if row['missing_skills']:
                st.warning(f"Candidate needs improvement in: {', '.join(row['missing_skills'])}")
    else:
        st.info("Compute rankings first.")

elif page == "Analytics Dashboard":
    st.title("Analytics Dashboard")
    if not st.session_state.rankings.empty:
        # Score distribution
        fig1 = px.histogram(st.session_state.rankings, x='final_score', nbins=10, title="Score Distribution")
        st.plotly_chart(fig1)
        
        # Skill frequency
        all_skills = [skill for skills in st.session_state.resumes_df['skills'] for skill in skills]
        skill_counts = pd.Series(all_skills).value_counts()
        fig2 = px.bar(skill_counts, title="Skill Frequency")
        st.plotly_chart(fig2)
        
        # Top missing skills
        all_missing = [skill for skills in st.session_state.rankings['missing_skills'] for skill in skills]
        missing_counts = pd.Series(all_missing).value_counts()
        fig3 = px.bar(missing_counts, title="Top Missing Skills")
        st.plotly_chart(fig3)
        
        # Word cloud
        all_text = ' '.join(st.session_state.resumes_df['processed_text'])
        wordcloud = WordCloud(background_color='white').generate(all_text)
        fig4, ax = plt.subplots()
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig4)
        
        # Role-fit comparison
        fig5 = px.bar(st.session_state.rankings.head(10), x='filename', y='final_score', title="Top 10 Candidates Fit")
        st.plotly_chart(fig5)
    else:
        st.info("Compute rankings first.")
    
    # Model evaluation simulation
    if st.button("Run Model Evaluation Simulation"):
        lr_metrics, nb_metrics, cm_fig = simulate_training()
        st.subheader("Logistic Regression Metrics")
        st.write(f"Accuracy: {lr_metrics[0]:.2f}, Precision: {lr_metrics[1]:.2f}, Recall: {lr_metrics[2]:.2f}, F1: {lr_metrics[3]:.2f}")
        st.subheader("Naive Bayes Metrics")
        st.write(f"Accuracy: {nb_metrics[0]:.2f}, Precision: {nb_metrics[1]:.2f}, Recall: {nb_metrics[2]:.2f}, F1: {nb_metrics[3]:.2f}")
        st.pyplot(cm_fig)