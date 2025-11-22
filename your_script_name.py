# ✅ Complete EEG ADHD Detection System with Child Assessment & Database + Report Generation

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt
import seaborn as sns
import os
import streamlit as st
import sqlite3
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from mne.preprocessing import ICA
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO
import base64

# Set page configuration
st.set_page_config(
    page_title="NeuroBridge",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2e86ab;
        border-bottom: 2px solid #2e86ab;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 15px;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .assessment-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #e9ecef;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    .report-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        text-align: center;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
    }
    .success-text {
        color: #28a745;
        font-weight: bold;
    }
    .warning-text {
        color: #ffc107;
        font-weight: bold;
    }
    .danger-text {
        color: #dc3545;
        font-weight: bold;
    }
    .info-text {
        color: #17a2b8;
        font-weight: bold;
    }
    .slider-container {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .report-section {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        border: 2px solid #e9ecef;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# Database setup
def init_database():
    conn = sqlite3.connect('neurochild_analytics.db')
    c = conn.cursor()
    
    # Create assessments table
    c.execute('''
        CREATE TABLE IF NOT EXISTS child_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            child_name TEXT,
            age INTEGER,
            gender TEXT,
            emotional_regulation REAL,
            social_interaction REAL,
            attention_span REAL,
            cognitive_flexibility REAL,
            working_memory REAL,
            processing_speed REAL,
            sleep_quality REAL,
            physical_activity REAL,
            adhd_probability REAL,
            assessment_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            notes TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def save_assessment_to_db(data):
    conn = sqlite3.connect('neurochild_analytics.db')
    c = conn.cursor()
    
    c.execute('''
        INSERT INTO child_assessments (
            child_name, age, gender, emotional_regulation, social_interaction,
            attention_span, cognitive_flexibility, working_memory, processing_speed,
            sleep_quality, physical_activity, adhd_probability, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        data['child_name'], data['age'], data['gender'],
        data['emotional_regulation'], data['social_interaction'],
        data['attention_span'], data['cognitive_flexibility'],
        data['working_memory'], data['processing_speed'],
        data['sleep_quality'], data['physical_activity'],
        data['adhd_probability'], data['notes']
    ))
    
    conn.commit()
    conn.close()

def get_all_assessments():
    conn = sqlite3.connect('neurochild_analytics.db')
    df = pd.read_sql('SELECT * FROM child_assessments ORDER BY assessment_date DESC', conn)
    conn.close()
    return df

def main():
    # Initialize database
    init_database()
    
    # Header Section
    st.markdown('<h1 class="main-header">🧠 NeuroBridge</h1>', unsafe_allow_html=True)
    
    # Navigation
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Dashboard", "👶 Child Assessment", "📊 EEG Analysis", "📈 History & Reports"])
    
    with tab1:
        show_dashboard()
    
    with tab2:
        show_child_assessment()
    
    with tab3:
        show_eeg_analysis()
    
    with tab4:
        show_history_reports()

def show_dashboard():
    st.markdown("## 📊 Overview Dashboard")
    
    # Get recent assessments
    assessments = get_all_assessments()
    
    if not assessments.empty:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Assessments", len(assessments))
        
        with col2:
            avg_prob = assessments['adhd_probability'].mean()
            st.metric("Average ADHD Probability", f"{avg_prob:.1%}")
        
        with col3:
            high_risk = len(assessments[assessments['adhd_probability'] > 0.7])
            st.metric("High Risk Cases", high_risk)
        
        with col4:
            recent = assessments['assessment_date'].iloc[0][:10]
            st.metric("Last Assessment", recent)
        
        # Recent assessments chart
        st.markdown("### Recent Assessments Trend")
        fig = px.line(assessments.head(10), x='assessment_date', y='adhd_probability',
                     title='ADHD Probability Over Time', markers=True)
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("No assessments yet. Start by adding a child assessment in the 'Child Assessment' tab.")

def show_child_assessment():
    st.markdown("## 👶 Child Assessment Form")
    
    with st.form("child_assessment_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Child Information")
            child_name = st.text_input("Child's Name", placeholder="Enter child's name")
            age = st.number_input("Age", min_value=2, max_value=18, value=8)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        
        with col2:
            st.markdown("### Assessment Date")
            assessment_date = st.date_input("Date of Assessment", datetime.now())
            notes = st.text_area("Clinical Notes", placeholder="Additional observations...")
        
        st.markdown("---")
        
        # Emotional & Social Section
        st.markdown("### 😊 Emotional & Social Development")
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown('<div class="slider-container">', unsafe_allow_html=True)
            emotional_regulation = st.slider(
                "Emotional Regulation", 
                min_value=0.0, max_value=1.0, value=0.8, step=0.1,
                help="Ability to manage and respond to emotional experiences"
            )
            st.markdown(f'<div style="text-align: center; font-weight: bold; color: {"#28a745" if emotional_regulation > 0.6 else "#dc3545"}">{emotional_regulation:.2f}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="slider-container">', unsafe_allow_html=True)
            social_interaction = st.slider(
                "Social Interaction", 
                min_value=0.0, max_value=1.0, value=0.7, step=0.1,
                help="Ability to interact and communicate with others"
            )
            st.markdown(f'<div style="text-align: center; font-weight: bold; color: {"#28a745" if social_interaction > 0.6 else "#dc3545"}">{social_interaction:.2f}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Behavioral Metrics Section
        st.markdown("### 🧠 Behavioral Metrics")
        
        metrics_cols = st.columns(2)
        
        with metrics_cols[0]:
            attention_span = st.slider(
                "Attention Span (1-10)", 
                min_value=1, max_value=10, value=6,
                help="Sustained attention ability"
            )
            
            cognitive_flexibility = st.slider(
                "Cognitive Flexibility", 
                min_value=0.0, max_value=2.0, value=1.2, step=0.1,
                help="Ability to switch between thinking about different concepts"
            )
            
            working_memory = st.slider(
                "Working Memory", 
                min_value=0.0, max_value=2.0, value=0.6, step=0.1,
                help="Ability to hold and manipulate information"
            )
        
        with metrics_cols[1]:
            processing_speed = st.slider(
                "Processing Speed", 
                min_value=0.0, max_value=2.0, value=0.8, step=0.1,
                help="Speed of cognitive processing"
            )
            
            sleep_quality = st.slider(
                "Sleep Quality", 
                min_value=0.0, max_value=2.0, value=1.0, step=0.1,
                help="Quality and consistency of sleep"
            )
            
            physical_activity = st.slider(
                "Physical Activity", 
                min_value=0.0, max_value=2.0, value=1.2, step=0.1,
                help="Level of daily physical activity"
            )
        
        # Calculate ADHD probability and domain scores
        adhd_probability = calculate_adhd_probability(
            emotional_regulation, social_interaction, attention_span,
            cognitive_flexibility, working_memory, processing_speed,
            sleep_quality, physical_activity
        )
        
        # Calculate domain scores for the report
        cognitive_score = calculate_cognitive_score(attention_span, cognitive_flexibility, working_memory, processing_speed)
        emotional_score = calculate_emotional_score(emotional_regulation, sleep_quality)
        social_score = calculate_social_score(social_interaction)
        
        st.markdown("---")
        st.markdown("### 📋 Assessment Summary")
        
        summary_col1, summary_col2 = st.columns(2)
        
        with summary_col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("ADHD Probability", f"{adhd_probability:.1%}")
            risk_level = "High" if adhd_probability > 0.7 else "Medium" if adhd_probability > 0.4 else "Low"
            risk_color = "danger-text" if adhd_probability > 0.7 else "warning-text" if adhd_probability > 0.4 else "success-text"
            st.markdown(f'<p class="{risk_color}">Risk Level: {risk_level}</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with summary_col2:
            # Create radar chart for visualization
            categories = ['Emotional', 'Social', 'Attention', 'Cognitive', 'Memory', 'Processing', 'Sleep', 'Activity']
            values = [
                emotional_regulation, social_interaction, 
                attention_span/10, cognitive_flexibility/2,
                working_memory/2, processing_speed/2,
                sleep_quality/2, physical_activity/2
            ]
            
            fig = go.Figure(data=go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself',
                fillcolor='rgba(102, 126, 234, 0.3)',
                line=dict(color='rgb(102, 126, 234)')
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=False,
                height=300
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Form buttons
        col5, col6 = st.columns(2)
        
        with col5:
            submitted = st.form_submit_button("💾 Save Assessment to Database", type="primary")
        
        with col6:
            generate_report = st.form_submit_button("📄 Generate Neurological Report", type="secondary")
        
        if submitted:
            if not child_name:
                st.error("Please enter the child's name")
                return
                
            assessment_data = {
                'child_name': child_name,
                'age': age,
                'gender': gender,
                'emotional_regulation': emotional_regulation,
                'social_interaction': social_interaction,
                'attention_span': attention_span,
                'cognitive_flexibility': cognitive_flexibility,
                'working_memory': working_memory,
                'processing_speed': processing_speed,
                'sleep_quality': sleep_quality,
                'physical_activity': physical_activity,
                'adhd_probability': adhd_probability,
                'notes': notes
            }
            
            save_assessment_to_db(assessment_data)
            st.success(f"✅ Assessment for {child_name} saved successfully!")
            
            # Show recommendation based on assessment
            show_recommendations(assessment_data)
        
        if generate_report:
            if not child_name:
                st.error("Please enter the child's name before generating report")
                return
                
            # Store data in session state for report generation
            st.session_state.report_data = {
                'child_name': child_name,
                'age': age,
                'gender': gender,
                'cognitive_score': cognitive_score,
                'emotional_score': emotional_score,
                'social_score': social_score,
                'adhd_probability': adhd_probability,
                'assessment_date': assessment_date.strftime("%Y-%m-%d")
            }
            
            # Show the report
            show_neurological_report()

def calculate_cognitive_score(attention, cognitive, memory, processing):
    """Calculate overall cognitive development score"""
    attention_norm = attention / 10
    cognitive_norm = cognitive / 2
    memory_norm = memory / 2
    processing_norm = processing / 2
    
    return (attention_norm + cognitive_norm + memory_norm + processing_norm) / 4 * 100

def calculate_emotional_score(emotional, sleep):
    """Calculate emotional wellbeing score"""
    emotional_norm = emotional
    sleep_norm = sleep / 2
    
    return (emotional_norm + sleep_norm) / 2 * 100

def calculate_social_score(social):
    """Calculate social development score"""
    return social * 100

def calculate_adhd_probability(emotional, social, attention, cognitive, memory, processing, sleep, activity):
    """Calculate ADHD probability based on assessment metrics"""
    # Weights for different factors
    weights = {
        'attention': 0.25,
        'emotional': 0.15,
        'social': 0.15,
        'cognitive': 0.15,
        'memory': 0.10,
        'processing': 0.10,
        'sleep': 0.05,
        'activity': 0.05
    }
    
    # Normalize values and calculate weighted score
    attention_score = 1 - (attention / 10)  # Lower attention = higher risk
    emotional_score = 1 - emotional
    social_score = 1 - social
    cognitive_score = 1 - (cognitive / 2)
    memory_score = 1 - (memory / 2)
    processing_score = 1 - (processing / 2)
    sleep_score = 1 - (sleep / 2)
    activity_score = 1 - (activity / 2)
    
    total_score = (
        attention_score * weights['attention'] +
        emotional_score * weights['emotional'] +
        social_score * weights['social'] +
        cognitive_score * weights['cognitive'] +
        memory_score * weights['memory'] +
        processing_score * weights['processing'] +
        sleep_score * weights['sleep'] +
        activity_score * weights['activity']
    )
    
    return min(total_score * 1.2, 1.0)  # Scale and cap at 1.0

def show_neurological_report():
    """Display the beautiful neurological report"""
    if 'report_data' not in st.session_state:
        st.warning("No assessment data available. Please complete the assessment first.")
        return
    
    data = st.session_state.report_data
    
    st.markdown("---")
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    st.markdown(f"# 🧠 Neurological Development Report")
    st.markdown(f"### For: {data['child_name']} | Age: {data['age']} | Gender: {data['gender']}")
    st.markdown(f"**Assessment Date:** {data['assessment_date']}")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Main metrics in cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown("## 🧠 Cognitive Development")
        st.markdown(f"# {data['cognitive_score']:.0f}%")
        st.markdown("Attention, Memory, Processing")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown("## 😊 Emotional Wellbeing")
        st.markdown(f"# {data['emotional_score']:.0f}%")
        st.markdown("Regulation, Stability, Sleep")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown("## 👥 Social Development")
        st.markdown(f"# {data['social_score']:.0f}%")
        st.markdown("Interaction, Communication")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Risk Level
    risk_level = "HIGH" if data['adhd_probability'] > 0.7 else "MEDIUM" if data['adhd_probability'] > 0.4 else "LOW"
    risk_color = "#dc3545" if risk_level == "HIGH" else "#ffc107" if risk_level == "MEDIUM" else "#28a745"
    
    st.markdown(f"""
    <div style='background: {risk_color}; color: white; padding: 2rem; border-radius: 15px; text-align: center; margin: 2rem 0;'>
        <h2 style='margin: 0;'>Risk Level: {risk_level}</h2>
        <h3 style='margin: 0;'>Probability of needing attention: {data['adhd_probability']:.1%}</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Detailed Analysis
    st.markdown("## 📊 Detailed Analysis")
    
    col4, col5 = st.columns(2)
    
    with col4:
        st.markdown("### 🎯 Strengths")
        strengths = []
        if data['cognitive_score'] > 70:
            strengths.append("Strong cognitive processing abilities")
        if data['emotional_score'] > 70:
            strengths.append("Good emotional regulation skills")
        if data['social_score'] > 70:
            strengths.append("Well-developed social interaction skills")
        if data['adhd_probability'] < 0.3:
            strengths.append("Low risk for attention-related concerns")
        
        if strengths:
            for strength in strengths:
                st.markdown(f"✅ {strength}")
        else:
            st.markdown("No significant strengths identified")
    
    with col5:
        st.markdown("### 📝 Recommendations")
        recommendations = []
        if data['cognitive_score'] < 60:
            recommendations.append("Cognitive training exercises")
        if data['emotional_score'] < 60:
            recommendations.append("Emotional regulation therapy")
        if data['social_score'] < 60:
            recommendations.append("Social skills development")
        if data['adhd_probability'] > 0.6:
            recommendations.append("Comprehensive neurological evaluation")
        
        if recommendations:
            for rec in recommendations:
                st.markdown(f"🔍 {rec}")
        else:
            st.markdown("Continue current development activities")
    
    # Action Plan
    st.markdown("## 🎯 Recommended Action Plan")
    
    if risk_level == "HIGH":
        st.markdown("""
        1. **Immediate comprehensive evaluation** by pediatric neurologist
        2. **Behavioral therapy** sessions 2-3 times per week
        3. **Parent training** and support programs
        4. **School accommodations** and IEP development
        5. **Regular follow-up** every 3 months
        """)
    elif risk_level == "MEDIUM":
        st.markdown("""
        1. **Monitoring** with monthly progress checks
        2. **Targeted interventions** based on specific needs
        3. **Parent education** on support strategies
        4. **School consultation** for classroom support
        5. **Re-assessment** in 6 months
        """)
    else:
        st.markdown("""
        1. **Continue** current development activities
        2. **Regular developmental monitoring**
        3. **Enrichment activities** to support growth
        4. **Annual re-assessment** for tracking progress
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("*This report is generated based on behavioral assessment and should be used in conjunction with professional medical evaluation.*")

def show_recommendations(assessment_data):
    st.markdown("### 💡 Recommendations")
    
    recommendations = []
    
    if assessment_data['attention_span'] < 5:
        recommendations.append("🔍 Implement structured attention-building exercises")
    
    if assessment_data['emotional_regulation'] < 0.6:
        recommendations.append("😊 Consider emotional regulation training and therapy")
    
    if assessment_data['social_interaction'] < 0.6:
        recommendations.append("👥 Encourage social skills groups and peer interactions")
    
    if assessment_data['sleep_quality'] < 1.0:
        recommendations.append("🌙 Improve sleep hygiene and establish consistent bedtime routine")
    
    if assessment_data['adhd_probability'] > 0.7:
        recommendations.append("🚨 High probability detected - recommend comprehensive evaluation")
    elif assessment_data['adhd_probability'] > 0.4:
        recommendations.append("⚠️ Moderate probability - suggest monitoring and follow-up")
    
    if not recommendations:
        recommendations.append("✅ Current assessment shows healthy development patterns")
    
    for rec in recommendations:
        st.write(f"- {rec}")

# EEG Analysis Functions (Integrated from your_script_app.py)
def run_eeg_analysis(data, l_freq, h_freq, test_size, show_plots):
    """Run the complete EEG analysis pipeline"""
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Step 1: Data Preparation
    status_text.text("🔍 Preparing data...")
    data_normal = data[data['class'] == 0]
    data_adhd = data[data['class'] == 1]
    
    if len(data_normal) == 0 or len(data_adhd) == 0:
        st.error("❌ One of the data subsets is empty! Check 'class' column values.")
        return
    
    progress_bar.progress(20)
    
    # Step 2: MNE Setup and Filtering
    status_text.text("⚡ Setting up MNE and filtering...")
    channel_names = data.columns.tolist()
    channel_names.remove('class')
    sfreq = 128
    
    info = mne.create_info(ch_names=channel_names, sfreq=sfreq, ch_types='eeg')
    montage = mne.channels.make_standard_montage('standard_1020')
    info.set_montage(montage)
    
    # Create raw objects and filter
    eeg_adhd_data = data_adhd.drop('class', axis=1).values.T
    raw_adhd = mne.io.RawArray(eeg_adhd_data, info)
    
    eeg_normal_data = data_normal.drop('class', axis=1).values.T
    raw_normal = mne.io.RawArray(eeg_normal_data, info)
    
    raw_normal_filtered = raw_normal.copy().filter(l_freq=l_freq, h_freq=h_freq, method='fir', verbose=False)
    raw_adhd_filtered = raw_adhd.copy().filter(l_freq=l_freq, h_freq=h_freq, method='fir', verbose=False)
    
    progress_bar.progress(40)
    
    # Step 3: ICA Processing
    status_text.text("🔄 Applying ICA for artifact removal...")
    ica_normal = ICA(n_components=19, random_state=42)
    ica_normal.fit(raw_normal_filtered)
    ica_normal.exclude = [2, 4, 17, 13, 12, 18]
    cleaned_eeg_normal = ica_normal.apply(raw_normal_filtered.copy())
    
    ica_adhd = ICA(n_components=19, random_state=42)
    ica_adhd.fit(raw_adhd_filtered)
    ica_adhd.exclude = [6, 10, 14, 16]
    cleaned_eeg_adhd = ica_adhd.apply(raw_adhd_filtered.copy())
    
    progress_bar.progress(60)
    
    # Step 4: Prepare ML Data
    status_text.text("📊 Preparing data for machine learning...")
    eeg_normal = cleaned_eeg_normal.get_data().T
    eeg_adhd = cleaned_eeg_adhd.get_data().T
    
    eeg_normal_df = pd.DataFrame(eeg_normal, columns=channel_names)
    eeg_adhd_df = pd.DataFrame(eeg_adhd, columns=channel_names)
    
    eeg_df = pd.concat([eeg_normal_df, eeg_adhd_df], axis=0)
    eeg_df.reset_index(drop=True, inplace=True)
    eeg_df['class'] = np.concatenate([np.zeros(len(eeg_normal_df)), np.ones(len(eeg_adhd_df))])
    
    progress_bar.progress(80)
    
    # Step 5: Machine Learning
    status_text.text("🤖 Training machine learning model...")
    X = eeg_df.drop('class', axis=1)
    y = eeg_df['class']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    
    progress_bar.progress(100)
    status_text.text("✅ Analysis complete!")
    
    # Display Results
    display_eeg_results(eeg_df, X_test, y_test, y_pred, accuracy, show_plots)

def display_eeg_results(eeg_df, X_test, y_test, y_pred, accuracy, show_plots):
    """Display the EEG analysis results with beautiful visualizations"""
    
    st.markdown('<h2 class="section-header">🎯 EEG Analysis Results</h2>', unsafe_allow_html=True)
    
    # Performance Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Model Accuracy", f"{accuracy:.2%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    with col2:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Precision", f"{precision:.2%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Recall", f"{recall:.2%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("F1-Score", f"{f1:.2%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Confusion Matrix
    st.markdown('<h2 class="section-header">📊 Confusion Matrix</h2>', unsafe_allow_html=True)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal (0)', 'ADHD (1)'], 
                yticklabels=['Normal (0)', 'ADHD (1)'],
                ax=ax)
    ax.set_title('Confusion Matrix - ADHD vs Normal Classification', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    st.pyplot(fig)
    
    # Detailed Metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Classification Report")
        report = classification_report(y_test, y_pred, target_names=['Normal (0)', 'ADHD (1)'], output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.format("{:.2f}").background_gradient(cmap='Blues'))
    
    with col2:
        st.markdown("### 🔍 Confusion Matrix Details")
        st.markdown(f"""
        <div style='background-color: #f8f9fa; padding: 1rem; border-radius: 10px;'>
            <p><span class='success-text'>True Negatives</span> (Normal correctly classified): <strong>{tn}</strong></p>
            <p><span class='warning-text'>False Positives</span> (Normal misclassified as ADHD): <strong>{fp}</strong></p>
            <p><span class='warning-text'>False Negatives</span> (ADHD misclassified as Normal): <strong>{fn}</strong></p>
            <p><span class='success-text'>True Positives</span> (ADHD correctly classified): <strong>{tp}</strong></p>
        </div>
        """, unsafe_allow_html=True)
    
    # Feature Importance (if show_plots is enabled)
    if show_plots:
        st.markdown('<h2 class="section-header">📈 EEG Signal Visualizations</h2>', unsafe_allow_html=True)
        
        # Sample EEG signals visualization
        st.markdown("### 🧠 Sample EEG Signals")
        
        # Create sample visualization
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Normal sample
        normal_sample = eeg_df[eeg_df['class'] == 0].iloc[0, :-1].values
        ax1.plot(normal_sample[:100], color='#2ecc71', linewidth=2)
        ax1.set_title('Normal EEG Sample', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Amplitude (µV)')
        ax1.grid(True, alpha=0.3)
        
        # ADHD sample
        adhd_sample = eeg_df[eeg_df['class'] == 1].iloc[0, :-1].values
        ax2.plot(adhd_sample[:100], color='#e74c3c', linewidth=2)
        ax2.set_title('ADHD EEG Sample', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Amplitude (µV)')
        ax2.set_xlabel('Time Points')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    # Download cleaned data
    st.markdown('<h2 class="section-header">💾 Export EEG Results</h2>', unsafe_allow_html=True)
    
    csv = eeg_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Cleaned EEG Data",
        data=csv,
        file_name="cleaned_eeg_data.csv",
        mime="text/csv",
        type="primary"
    )

def show_eeg_analysis():
    st.markdown("## 📊 EEG Analysis")
    
    # Sidebar for file upload and parameters
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/2409/2409554.png", width=100)
        st.markdown("### 📁 Data Configuration")
        
        # File upload
        uploaded_file = st.file_uploader("Upload EEG Dataset", type=['csv'])
        
        st.markdown("### ⚙️ Processing Parameters")
        l_freq = st.slider("Low Frequency Cutoff (Hz)", 1, 10, 4)
        h_freq = st.slider("High Frequency Cutoff (Hz)", 30, 50, 40)
        test_size = st.slider("Test Set Size (%)", 10, 40, 30) / 100
        
        st.markdown("### 🎨 Display Options")
        show_raw_data = st.checkbox("Show Raw Data", value=True)
        show_plots = st.checkbox("Show Visualization Plots", value=True)
        
        if st.button("🚀 Run Full Analysis", type="primary"):
            st.session_state.run_analysis = True
        else:
            if 'run_analysis' not in st.session_state:
                st.session_state.run_analysis = False

    # Main EEG analysis content
    if uploaded_file is not None:
        try:
            # Load and display dataset
            st.markdown('<h2 class="section-header">📊 EEG Dataset Overview</h2>', unsafe_allow_html=True)
            
            data = pd.read_csv(uploaded_file)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Samples", len(data))
            with col2:
                st.metric("Total Features", len(data.columns))
            with col3:
                normal_count = len(data[data['class'] == 0]) if 'class' in data.columns else "N/A"
                st.metric("Normal Samples", normal_count)
            with col4:
                adhd_count = len(data[data['class'] == 1]) if 'class' in data.columns else "N/A"
                st.metric("ADHD Samples", adhd_count)
            
            if show_raw_data:
                with st.expander("View Raw EEG Data"):
                    st.dataframe(data.head(10))
            
            # Class distribution pie chart
            if 'class' in data.columns:
                normal_count = len(data[data['class'] == 0])
                adhd_count = len(data[data['class'] == 1])
                
                fig_pie = go.Figure(data=[go.Pie(
                    labels=['Normal', 'ADHD'],
                    values=[normal_count, adhd_count],
                    hole=.3,
                    marker_colors=['#2ecc71', '#e74c3c']
                )])
                fig_pie.update_layout(title="EEG Data Class Distribution")
                st.plotly_chart(fig_pie, use_container_width=True)
            
            if st.session_state.run_analysis:
                # Run the full EEG analysis
                if 'class' not in data.columns:
                    st.error("❌ EEG dataset must contain a 'class' column (0 for normal, 1 for ADHD)")
                else:
                    run_eeg_analysis(data, l_freq, h_freq, test_size, show_plots)
                
        except Exception as e:
            st.error(f"Error processing EEG file: {str(e)}")
    else:
        # Welcome section when no file is uploaded
        st.markdown("""
        <div style='text-align: center; padding: 4rem 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white;'>
            <h2>EEG Analysis Module</h2>
            <p style='font-size: 1.2rem;'>Upload your EEG dataset to begin signal processing and classification</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📋 How to Use EEG Analysis:")
            st.markdown("""
            1. **Upload** your EEG dataset in CSV format
            2. **Ensure** dataset has a 'class' column (0=normal, 1=ADHD)
            3. **Adjust** processing parameters in the sidebar
            4. **Click** 'Run Full Analysis' to start processing
            5. **View** results and visualizations
            """)
            
        with col2:
            st.markdown("### 🔬 EEG Analysis Pipeline:")
            st.markdown("""
            - ✅ Data loading and validation
            - ✅ Signal filtering (custom frequency range)
            - ✅ ICA artifact removal
            - ✅ Feature extraction
            - ✅ Machine learning classification
            - ✅ Performance visualization
            - 📊 Model accuracy metrics
            - 📈 Signal visualizations
            - 💾 Export cleaned data
            """)

def show_history_reports():
    st.markdown("## 📈 Assessment History & Reports")
    
    assessments = get_all_assessments()
    
    if not assessments.empty:
        st.dataframe(assessments.drop('id', axis=1), use_container_width=True)
        
        csv = assessments.to_csv(index=False)
        st.download_button(
            label="📥 Download All Assessments",
            data=csv,
            file_name=f"neurochild_assessments_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
        
        # Show some analytics
        st.markdown("### 📊 Assessment Analytics")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_age = px.histogram(assessments, x='age', title='Age Distribution', 
                                  color_discrete_sequence=['#667eea'])
            st.plotly_chart(fig_age, use_container_width=True)
        
        with col2:
            fig_prob = px.box(assessments, y='adhd_probability', title='ADHD Probability Distribution',
                             color_discrete_sequence=['#764ba2'])
            st.plotly_chart(fig_prob, use_container_width=True)
            
    else:
        st.info("No assessment history found.")

if __name__ == "__main__":
    main()