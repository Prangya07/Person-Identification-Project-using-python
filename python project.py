#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# --- 1. Load the Dataset and Prepare Features ---
file_path = "person_identification_dataset (1).csv"
df = pd.read_csv(file_path)

# Combine the scene and reference descriptions into one feature
df['Task_Description'] = (
    df['Scene_Description'] + ' [SEP] ' + df['Reference_Person_Description']
)
X = df['Task_Description']
y = df['Is_Present_Label']

# --- 2. Split the Data ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 3. Feature Extraction (TF-IDF Vectorization) ---
# Initialize and fit the vectorizer on the training data
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --- 4. Train the Best Performing Model (Linear SVM) ---
print("Training the Linear SVM model...")
model = LinearSVC(random_state=42, max_iter=10000)
model.fit(X_train_vec, y_train)
print("Training complete.")

# --- 5. Evaluate Test Set Accuracy ---
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Test Accuracy: {accuracy:.4f}")

print("\n--- Testing New Data ---")

# Define two scenarios for testing: one expected True, one expected False

# Scenario 1: Expected True (Person with blonde hair IS present)
new_scene_1 = "In a busy street, Alex has blonde hair and is wearing a red jacket. Ben has black hair and a scarf."
new_ref_person_1 = "a person with blonde hair"

# Scenario 2: Expected False (Person with blue hat is NOT present)
new_scene_2 = "In a quiet library, Chloe has brown hair and glasses. David has grey hair and a backpack."
new_ref_person_2 = "someone wearing a blue hat"


# Combine the new data entries for model input
new_data_X = [
    new_scene_1 + ' [SEP] ' + new_ref_person_1,
    new_scene_2 + ' [SEP] ' + new_ref_person_2
]

# 6.1. Vectorize the new data using the *fitted* vectorizer
new_data_vec = vectorizer.transform(new_data_X)

# 6.2. Predict using the trained model
predictions = model.predict(new_data_vec)

# 6.3. Display the evaluation result
print(f"\nTest Case 1: Is '{new_ref_person_1}' present in the scene?")
print(f"Prediction: {predictions[0]} (Expected: True)")
print("-" * 30)
print(f"Test Case 2: Is '{new_ref_person_2}' present in the scene?")
print(f"Prediction: {predictions[1]} (Expected: False)")
print("-" * 30)


# In[ ]:




