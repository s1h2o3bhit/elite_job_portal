import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

# 1. Load Data
df = pd.read_csv('Indian_Fresher_Salary_Skills_2025.csv')

# 2. Encoders
le_role = LabelEncoder()
df['role_enc'] = le_role.fit_transform(df['role'])
le_city = LabelEncoder()
df['city_enc'] = le_city.fit_transform(df['city'])

# --- Problem 1: Salary Prediction ---
X_reg = df[['role_enc', 'city_enc', 'experience_required', 'internship_experience']]
y_reg = df['salary_lpa']
reg_model = RandomForestRegressor(n_estimators=100).fit(X_reg, y_reg)

# --- Problem 3: Job Role Classification (NLP) ---
tfidf = TfidfVectorizer(max_features=500)
X_nlp = tfidf.fit_transform(df['skills'].fillna(''))
clf_role = RandomForestClassifier().fit(X_nlp, df['role_enc'])

# --- Problem 5: Application Success (Offer Made Prediction) ---
X_suc = df[['selection_rounds', 'aptitude_test', 'coding_test', 'interview_count']]
clf_success = RandomForestClassifier().fit(X_suc, df['offer_made'])

# Save Assets
with open('project_assets.pkl', 'wb') as f:
    pickle.dump({
        'reg': reg_model, 'clf_role': clf_role, 'clf_suc': clf_success,
        'le_role': le_role, 'le_city': le_city, 'tfidf': tfidf
    }, f)

print(" Phase 1: AI Engines Trained.")