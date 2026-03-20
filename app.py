import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np

# --- CONFIGURATION ---
st.set_page_config(page_title="2025 Indian Job Market AI", layout="wide")

# --- LOAD DATA & MODELS ---
@st.cache_data
def load_data():
    df = pd.read_csv('Indian_Fresher_Salary_Skills_2025.csv')
    return df

df = load_data()

# Load AI models (Try/Except to handle missing files)
try:
    sal_model = joblib.load('salary_model.pkl')
    role_model = joblib.load('role_model.pkl')
    le_role = joblib.load('role_encoder.pkl')
    le_city = joblib.load('city_encoder.pkl')
    model_loaded = True
except:
    model_loaded = False

# --- SIDEBAR: RECRUITER QUERYING (Problem 6) ---
st.sidebar.header(" Recruiter Search Engine")
st.sidebar.info("Ask specific queries about the job market.")

q_city = st.sidebar.selectbox("Select City", options=['All'] + list(df['city'].unique()))
q_salary = st.sidebar.slider("Minimum Salary (LPA)", 0.0, 15.0, 5.0)

# Natural Language Simulation: "How many jobs in [City] pay > [Salary]?"
filtered_df = df.copy()
if q_city != 'All':
    filtered_df = filtered_df[filtered_df['city'] == q_city]
filtered_df = filtered_df[filtered_df['salary_lpa'] >= q_salary]

st.sidebar.metric("Jobs Found", len(filtered_df))
if not filtered_df.empty:
    st.sidebar.write(f"Avg. Offer in this segment: {filtered_df['salary_lpa'].mean():.2f} LPA")

# --- MAIN DASHBOARD ---
st.title(" CareerAI: Senior Data Science Dashboard 2025")
st.markdown("---")

tab1, tab2, tab3 = st.tabs([" AI Predictions", " Market Hotspots", " Skill Gap Analysis"])

# --- TAB 1: AI PREDICTIONS (Problems 1 & 3) ---
with tab1:
    st.header("Salary & Role Prediction Engine")
    
    if not model_loaded:
        st.error("AI Models not found! Please run the training script in your Jupyter Notebook first.")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Predict Your Salary (Problem 1)")
            in_role = st.selectbox("Your Desired Role", le_role.classes_)
            in_city = st.selectbox("Work Location", le_city.classes_)
            in_exp = st.radio("Experience Level", [0, 1], format_func=lambda x: "Fresher" if x==0 else "1+ Year")
            in_intern = st.checkbox("Have Internship Experience?")
            
            # Prepare Input
            role_idx = le_role.transform([in_role])[0]
            city_idx = le_city.transform([in_city])[0]
            features = np.array([[role_idx, city_idx, in_exp, 1 if in_intern else 0]])
            
            if st.button("Calculate Expected Salary"):
                prediction = sal_model.predict(features)[0]
                st.success(f"Estimated Salary: **₹ {prediction:.2f} LPA**")

        with col2:
            st.subheader("Categorize My Role (Problem 3)")
            st.write("Predict job category based on market data.")
            in_sal_input = st.number_input("What is the offered Salary (LPA)?", 2.0, 20.0, 7.0)
            in_remote = st.selectbox("Work Mode", [0, 1], format_func=lambda x: "On-site" if x==0 else "Remote")
            
            if st.button("Classify Job Category"):
                # Features: [salary_lpa, experience_required, remote]
                class_features = np.array([[in_sal_input, in_exp, in_remote]])
                role_pred_idx = role_model.predict(class_features)[0]
                role_pred_name = le_role.inverse_transform([role_pred_idx])[0]
                st.warning(f"This job profile aligns best with: **{role_pred_name}**")

# --- TAB 2: MARKET HOTSPOTS (Problems 2 & 5) ---
with tab2:
    st.header("Hiring Demand & Volume")
    
    # Problem 2: Hotspots
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.subheader("Hiring Hotspots (DS vs Web Dev)")
        target_roles = ["Data Scientist", "Web Developer"]
        hotspot_df = df[df['role'].isin(target_roles)]
        fig_hot = px.histogram(hotspot_df, x='city', color='role', barmode='group',
                              title="Regional Demand Comparison", color_discrete_sequence=['#636EFA', '#EF553B'])
        st.plotly_chart(fig_hot, use_container_width=True)

    # Problem 5: Application Volume Proxy
    with col_b:
        st.subheader("Predicted Application Volume")
        # Logic: Frequency of role/city combination
        vol_data = df.groupby(['role', 'city']).size().reset_index(name='Volume')
        fig_vol = px.scatter(vol_data, x='city', y='role', size='Volume', color='Volume',
                            title="Application Success (High Volume Areas)", color_continuous_scale="Viridis")
        st.plotly_chart(fig_vol, use_container_width=True)

# --- TAB 3: SKILL GAP ANALYSIS (Problem 4) ---
with tab3:
    st.header("Skills for the Future")
    
    exp_filter = st.selectbox("Compare Skills for:", ["Fresher (0 Exp)", "Senior (1 Exp)"])
    target_exp = 0 if "Fresher" in exp_filter else 1
    
    skills_series = df[df['experience_required'] == target_exp]['skills'].str.split(',').explode().str.strip()
    top_5 = skills_series.value_counts().head(5)
    
    st.write(f"Top 5 Skills in Demand for **{exp_filter}** roles:")
    fig_skills = px.bar(top_5, x=top_5.values, y=top_5.index, orientation='h', 
                        labels={'x':'Count', 'index':'Skill'}, color=top_5.values)
    st.plotly_chart(fig_skills, use_container_width=True)
    
    st.markdown("""
    **Senior Analyst Note:** - Transitioning from Fresher to Senior requires moving beyond **SQL/Java** and mastering **Linux/Power BI**.
    - Cloud skills (AWS) are universally required across all levels.
    """)