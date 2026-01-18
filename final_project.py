import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =====================
# Load dataset
# =====================
# !git clone https://github.com/talha-khondoker/kaggle-dataset
# df = pd.read_csv("/content/kaggle-dataset/diabetes.csv")
df = pd.read_csv("diabetes.csv")

# =====================
# Data Preprocessing 
# =====================

cols_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_fix] = df[cols_fix].replace(0, np.nan)
df.fillna(df.mean(), inplace=True)

df['BMI_Cat'] = pd.cut(df['BMI'],
                       bins=[0, 18.5, 24.9, 29.9, float('inf')],
                       labels=['Underweight', 'Normal', 'Overweight', 'Obese'])

# Outlier 
Q1 = df['Insulin'].quantile(0.25)
Q3 = df['Insulin'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['Insulin'] >= (Q1 - 1.5 * IQR)) & (df['Insulin'] <= (Q3 + 1.5 * IQR))]

# Target and features
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# =====================
# Column split
# =====================
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['category', 'object']).columns

# =====================
# Preprocessing Pipeline
# =====================
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, numeric_features),
    ('cat', cat_transformer, categorical_features)
])

# =====================
# Random Forest Model
# =====================
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)

# =====================
# Full Pipeline
# =====================
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', rf_model)
])

# =====================
# Train-test split
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf_pipeline.fit(X_train, y_train)

# =====================
# Evaluation
# =====================
y_pred = rf_pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =====================
# Save model (IMPORTANT)
# =====================
with open("diabetes_rf_pipeline.pkl", "wb") as f:
    pickle.dump(rf_pipeline, f)

# print("✅ Diabetes Random Forest pipeline saved as diabetes_rf_pipeline.pkl")