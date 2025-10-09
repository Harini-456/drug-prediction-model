import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import joblib

# Ensure model directory exists
os.makedirs("model", exist_ok=True)

# Load dataset
drug_df = pd.read_csv("data/drug200.csv")
drug_df = drug_df.sample(frac=1, random_state=42)  # shuffle rows

# Convert categorical columns to numeric using LabelEncoder
le_sex = LabelEncoder()
le_bp = LabelEncoder()
le_chol = LabelEncoder()

drug_df['Sex'] = le_sex.fit_transform(drug_df['Sex'])
drug_df['BP'] = le_bp.fit_transform(drug_df['BP'])
drug_df['Cholesterol'] = le_chol.fit_transform(drug_df['Cholesterol'])

# Features and labels
X = drug_df.drop("Drug", axis=1).values
y = drug_df["Drug"].values

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define numerical columns
num_col = [0, 1, 2, 3, 4]  # All columns are now numeric

# Create pipeline
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train model
pipe.fit(X_train, y_train)

# Save trained model with lower protocol version
joblib.dump(pipe, "model/drug_pipeline.joblib", protocol=3)

# Save encoders for later use
encoders = {
    'sex_encoder': le_sex,
    'bp_encoder': le_bp,
    'chol_encoder': le_chol
}
joblib.dump(encoders, "model/encoders.joblib", protocol=3)

print("🎉 Training complete — Model and encoders saved to model/ directory")