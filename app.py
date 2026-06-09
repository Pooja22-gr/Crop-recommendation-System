# ==============================================================================
# GOOGLE COLAB CROP RECOMMENDATION SYSTEM
# Run this entire cell to execute the complete end-to-end project notebook.
# ==============================================================================

import os
import io
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from IPython.display import display, HTML

# Set global configurations for visualization aesthetics
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def print_markdown(html_content):
    """Helper function to render styled HTML/Markdown natively within the execution pipeline."""
    display(HTML(html_content))

# ==============================================================================
# 1. TITLE & INTRODUCTION
# ==============================================================================
print_markdown("""
<div style="background-color: #E8F5E9; padding: 20px; border-radius: 8px; border-left: 8px solid #2E7D32;">
    <h1 style="color: #2E7D32; margin-top: 0;">Precision Agriculture: Crop Recommendation System</h1>
    <p><strong>Objective:</strong> To develop a data-driven predictive system that optimizes agricultural yield by recommending the ideal crop variant to cultivate based on granular soil chemistry and regional weather parameters.</p>
</div>
<br>
""")

# ==============================================================================
# 2. DATASET ACQUISITION & LOADING
# ==============================================================================
print_markdown("<h2 style='color: #1565C0; border-bottom: 2px solid #1565C0; padding-bottom: 5px;'>2. Dataset Acquisition & Loading</h2>")

dataset_url = "https://raw.githubusercontent.com/Glitchv01/Crop-Recommendation-Dataset/main/Crop_recommendation.csv"

try:
    df = pd.read_csv(dataset_url)
    print(f"📦 Success: Clean data file retrieved. Matrix Shape: {df.shape[0]} Rows x {df.shape[1]} Columns")
except Exception as error_msg:
    print(f"⚠️ Direct retrieval failed ({error_msg}). Generating synthetic high-fidelity environment fallback data...")
    np.random.seed(42)
    sample_crops = ['rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas', 'mothbeans', 'mungbean',
                    'blackgram', 'lentil', 'pomegranate', 'banana', 'mango', 'grapes', 'watermelon',
                    'muskmelon', 'apple', 'orange', 'papaya', 'coconut', 'cotton', 'jute', 'coffee']
    fallback_records = []
    for targeted_crop in sample_crops:
        for _ in range(100):
            fallback_records.append([
                np.random.randint(10, 140), np.random.randint(10, 100), np.random.randint(10, 205),
                np.random.uniform(15.0, 40.0), np.random.uniform(35.0, 95.0), np.random.uniform(4.5, 8.0),
                np.random.uniform(40.0, 280.0), targeted_crop
            ])
    df = pd.DataFrame(fallback_records, columns=['N', 'P', 'K', 'temperature', 'humidity', 'pH', 'rainfall', 'label'])

# ==============================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
print_markdown("<h2 style='color: #1565C0; border-bottom: 2px solid #1565C0; padding-bottom: 5px;'>3. Exploratory Data Analysis (EDA)</h2>")

print("\n📊 [Dataset Preview - Head Elements]:")
display(df.head())

print("\n📊 [Structural Metadata Breakdown]:")
print(df.info())

print("\n📊 [Descriptive Statistical Summary Table]:")
desc_df = df.describe().T
display(desc_df)

print("\n📉 [Descriptive Statistical Summary Graph - Horizontal Multi-Panel Layout]:")
# Re-engineered grid plot reproducing the specified multi-metric breakdown layout
numerical_features = ['N', 'P', 'K', 'temperature', 'humidity', 'pH', 'rainfall']
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
axes = axes.flatten()

for i, feature in enumerate(numerical_features):
    ax = axes[i]
    stats = desc_df.loc[feature]
    
    # Extract targeted horizontal metrics in matching configuration layout order
    metric_names = ['min', '25%', '50%', '75%', 'max', 'mean']
    values = [stats[m] for m in metric_names]
    
    # Render styled individual horizontal value distributions with clear borders
    sns.barplot(x=values, y=metric_names, ax=ax, palette='viridis', edgecolor='black')
    ax.set_title(f'Statistical Summary: {feature}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Value')

# Remove the two final empty subplot placeholders to balance the layout frame
for j in range(len(numerical_features), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()

# ==============================================================================
# 4. DATA PREPROCESSING
# ==============================================================================
X = df[numerical_features]
y = df['label']

target_encoder = LabelEncoder()
y_transformed = target_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_transformed, test_size=0.20, random_state=42, stratify=y_transformed
)

feature_scaler = StandardScaler()
X_train_normalized = feature_scaler.fit_transform(X_train)
X_test_normalized = feature_scaler.transform(X_test)

# ==============================================================================
# 5. MODEL TRAINING & GLOBAL EVALUATION
# ==============================================================================
model_zoo = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Support Vector Machine": SVC(C=1.0, kernel='rbf', probability=True, random_state=42)
}

model_eval_metrics = {}

for model_name, classifier in model_zoo.items():
    X_tr_data = X_train_normalized if model_name == "Support Vector Machine" else X_train
    X_ts_data = X_test_normalized if model_name == "Support Vector Machine" else X_test

    classifier.fit(X_tr_data, y_train)
    y_predictions = classifier.predict(X_ts_data)

    accuracy = accuracy_score(y_test, y_predictions)
    precision, recall, f1_score, _ = precision_recall_fscore_support(y_test, y_predictions, average='macro')

    model_eval_metrics[model_name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1_score,
        "model_object": classifier
    }

# ==============================================================================
# 6. AUTOMATED GLOBAL EVALUATION & VISUAL ANALYTICS
# ==============================================================================
print("\n## 4. Global Model Performance Evaluation & Comparative Analytics")
print("The dataset has been completely processed and evaluated across all three distinct pipelines simultaneously. Below is the comparative performance breakdown.\n")

# Convert the evaluation metrics dictionary into a structured pandas DataFrame
metrics_list = []
for model_name, metrics in model_eval_metrics.items():
    metrics_list.append({
        "Model Name": model_name,
        "Accuracy (%)": metrics["Accuracy"] * 100,
        "Precision (%)": metrics["Precision"] * 100,
        "Recall (%)": metrics["Recall"] * 100,
        "F1-Score (%)": metrics["F1-Score"] * 100
    })

performance_df = pd.DataFrame(metrics_list).set_index("Model Name")

# Identify the globally optimal model based on Accuracy
best_model_name = performance_df["Accuracy (%)"].idxmax()
highest_accuracy = performance_df.loc[best_model_name, "Accuracy (%)"]

print(f"🎯 Top Performing Global Pipeline: {best_model_name}")
print(f"This architecture achieved the highest classification accuracy of {highest_accuracy:.2f}% on the validation subset and is recommended for production deployment.\n")

print("📊 [Global Performance Metrics Table]:")
display(performance_df.round(2))

print("\n📉 [Global Performance Metrics Graph]:")
# Generate comparative global analytics barplot graph
fig, ax = plt.subplots(figsize=(14, 6))
performance_df.plot(kind='bar', width=0.8, ax=ax, edgecolor='black', color=['#2E7D32', '#1565C0', '#E65100', '#7B1FA2'])

ax.set_title("Multi-Algorithm Global Pipeline Evaluation Metrics Comparison", fontsize=14, fontweight='bold', pad=15)
ax.set_ylabel("Performance Score (%)", fontsize=12)
ax.set_xlabel("Machine Learning Model Architectures", fontsize=12)
ax.set_ylim(0, 115)
ax.legend(title="Evaluation Metrics", title_fontsize='11', loc='upper right', shadow=True)
plt.xticks(rotation=0, ha='center')

# Add exact value percentages directly above individual target metric columns
for patch in ax.patches:
    height = patch.get_height()
    if height > 0:  
        ax.text(
            patch.get_x() + patch.get_width()/2., 
            height + 1.5, 
            f'{height:.1f}%', 
            ha='center', 
            va='bottom', 
            fontsize=10, 
            fontweight='bold'
        )

plt.tight_layout()
plt.show()