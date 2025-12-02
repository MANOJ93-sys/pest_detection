import pandas as pd
import random
import numpy as np

# Define realistic categorical sets
regions = ["Tumkur", "Gubbi", "Tiptur", "Madhugiri", "Sira", "Koratagere", "Pavagada", "Kunigal", "Turuvekere"]
crops = ["Ragi", "Maize", "Tomato", "Groundnut", "Paddy", "Sugarcane"]
crop_stages = ["Seedling", "Vegetative", "Flowering", "Maturity"]
soil_types = ["Red soil", "Black soil", "Clay", "Sandy"]

data = []

# Region-based bias (e.g., Sira & Pavagada are drier, Madhugiri more humid)
region_bias = {
    "Sira": {"temp": +2, "humidity": -10, "rainfall": -30},
    "Pavagada": {"temp": +3, "humidity": -8, "rainfall": -40},
    "Madhugiri": {"temp": -1, "humidity": +10, "rainfall": +20},
    "Tumkur": {"temp": 0, "humidity": 0, "rainfall": 0},
    "Gubbi": {"temp": -0.5, "humidity": +5, "rainfall": +10},
    "Tiptur": {"temp": +1, "humidity": -2, "rainfall": 0},
    "Koratagere": {"temp": 0, "humidity": +4, "rainfall": +5},
    "Kunigal": {"temp": 0, "humidity": +5, "rainfall": +15},
    "Turuvekere": {"temp": 0, "humidity": +3, "rainfall": +10}
}

# Crop & stage sensitivity — some crops are pest-prone in certain stages
crop_stage_risk = {
    "Tomato": {"Flowering": 1.2, "Maturity": 1.1, "Seedling": 0.9, "Vegetative": 1.0},
    "Paddy": {"Seedling": 1.1, "Vegetative": 1.2, "Flowering": 1.3, "Maturity": 1.0},
    "Ragi": {"Vegetative": 1.1, "Maturity": 0.9},
    "Maize": {"Vegetative": 1.0, "Flowering": 1.1},
    "Groundnut": {"Flowering": 1.2, "Maturity": 1.0},
    "Sugarcane": {"Vegetative": 1.1, "Maturity": 1.1}
}

# Soil moisture & pH dependency based on soil type
soil_factors = {
    "Clay": {"moisture_boost": +5, "ph_shift": -0.2},
    "Sandy": {"moisture_boost": -5, "ph_shift": +0.3},
    "Black soil": {"moisture_boost": +3, "ph_shift": +0.1},
    "Red soil": {"moisture_boost": 0, "ph_shift": 0}
}

for _ in range(2000):
    region = random.choice(regions)
    crop = random.choice(crops)
    stage = random.choice(crop_stages)
    soil = random.choice(soil_types)

    # Base environmental data
    temperature = np.clip(random.gauss(30 + region_bias[region]["temp"], 3), 18, 40)
    humidity = np.clip(random.gauss(60 + region_bias[region]["humidity"], 10), 25, 95)
    rainfall = np.clip(random.gauss(80 + region_bias[region]["rainfall"], 40), 0, 250)
    soil_moisture = np.clip(random.gauss(35 + soil_factors[soil]["moisture_boost"], 10), 5, 70)
    soil_ph = np.clip(random.gauss(6.8 + soil_factors[soil]["ph_shift"], 0.4), 5.0, 8.5)

    # Compute base risk score (with non-linear interaction)
    risk_score = (
        0.4 * humidity +
        0.5 * temperature +
        0.2 * rainfall -
        1.8 * soil_ph +
        np.random.normal(0, 3)  # <-- adds random noise
    )

    # Apply crop & stage sensitivity
    risk_score *= crop_stage_risk[crop].get(stage, 1.0)

    # Determine pest risk label — add randomness to make it less deterministic
    if risk_score + np.random.uniform(-5, 5) > 65:
        pest_risk = "High"
    elif risk_score + np.random.uniform(-5, 5) > 45:
        pest_risk = "Medium"
    else:
        pest_risk = "low"

    data.append([
        region, temperature, humidity, rainfall, soil_moisture,
        soil_ph, crop, stage, soil, round(risk_score, 2), pest_risk
    ])

# Build DataFrame
df = pd.DataFrame(data, columns=[
    "region", "temperature", "humidity", "rainfall",
    "soil_moisture", "soil_ph", "crop_type",
    "crop_stage", "soil_type", "risk_score", "pest_risk"
])

df.head(10)


df

risk_counts = df['pest_risk'].value_counts()

print("📊 Pest Risk Level Distribution:")
print(risk_counts)

df["risk_score"].describe()


import matplotlib.pyplot as plt

risk_counts.plot(kind='bar', color=['green', 'orange', 'red'])
plt.title("Pest Risk Level Distribution in Tumkur Dataset")
plt.xlabel("Pest Risk Level")
plt.ylabel("Number of Samples")
plt.show()


df.info()

df.describe()

import matplotlib.pyplot as plt
import seaborn as sns

# Set style for clean visuals
sns.set(style="whitegrid", palette="viridis", font_scale=1.1)

# ---------------------------
# 1️⃣ Visualize numeric feature distributions
# ---------------------------
numeric_cols = ["temperature", "humidity", "rainfall", "soil_moisture", "soil_ph", "risk_score"]

plt.figure(figsize=(15, 10))
for i, col in enumerate(numeric_cols, 1):
    plt.subplot(2, 3, i)
    sns.histplot(df[col], kde=True, bins=20, color="skyblue")
    plt.title(f"{col.capitalize()} Distribution", fontsize=12)
plt.tight_layout()
plt.show()



# 3️⃣ Visualize categorical feature counts
# ---------------------------
categorical_cols = ["region", "crop_type", "crop_stage", "soil_type"]

plt.figure(figsize=(15, 10))
for i, col in enumerate(categorical_cols, 1):
    plt.subplot(2, 2, i)
    sns.countplot(data=df, x=col, hue="pest_risk", palette="coolwarm")
    plt.title(f"{col.capitalize()} by Pest Risk")
    plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 4️⃣ Correlation heatmap
# ---------------------------
plt.figure(figsize=(8,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="crest", fmt=".2f")
plt.title("Feature Correlation Heatmap", fontsize=13)
plt.show()

# Columns to encode
categorical_cols = ["region", "crop_type", "crop_stage", "soil_type"]

# Perform one-hot encoding and convert to int
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True).astype(int, errors='ignore')




categorical_cols

# Convert boolean columns (if any) to integer 0/1
for col in df_encoded.select_dtypes(include='bool').columns:
    df_encoded[col] = df_encoded[col].astype(int)


df_encoded

# Show encoded dataset
print("✅ One-hot encoding complete. Numeric data ready.\n")
print(df_encoded.head())

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df_encoded['pest_risk'] = le.fit_transform(df_encoded['pest_risk'])
print("🎯 Encoded pest_risk mapping:", dict(zip(le.classes_, le.transform(le.classes_))))


df.info()

df_encoded.columns

#split data into input and target variable
from sklearn.model_selection import train_test_split

X = df_encoded.drop(['pest_risk','risk_score'], axis=1)
y = df_encoded['pest_risk']



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


#scale the data

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from xgboost import XGBClassifier
import pandas as pd
import matplotlib.pyplot as plt

# Define models
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
}

results = {}

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    results[name] = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1
    }

    print(f"🔹 {name} REPORT 🔹")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    print("-" * 80)

# Convert to DataFrame
results_df = pd.DataFrame(results).T

# Display summary
print("📊 Model Comparison Summary:\n")
print(results_df)

# --- Visualization ---
plt.figure(figsize=(8,5))
results_df.plot(kind='bar', figsize=(9,6), colormap='viridis', title='Model Performance Comparison')
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()


from sklearn.model_selection import cross_val_score, GridSearchCV
import numpy as np

# --- 1️⃣ CROSS-VALIDATION FOR ALL MODELS ---
cv_results = {}

for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    cv_results[name] = {
        'CV Mean Accuracy': scores.mean(),
        'CV Std': scores.std()
    }

cv_df = pd.DataFrame(cv_results).T
print("📊 Cross-Validation Summary:\n")
print(cv_df)
print("-" * 70)

# --- 2️⃣ XGBOOST HYPERPARAMETER TUNING ---
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

xgb_tuned = XGBClassifier(
    eval_metric='mlogloss',
    random_state=42,
    use_label_encoder=False
)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

grid_search = GridSearchCV(
    estimator=xgb_tuned,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    verbose=1,
    n_jobs=-1
)

print("🚀 Running XGBoost Grid Search...")
grid_search.fit(X_train_scaled, y_train)

print("\n✅ Best Parameters for XGBoost:")
print(grid_search.best_params_)

print("\n🏆 Best Cross-Validated Accuracy:", grid_search.best_score_)

# --- 3️⃣ Evaluate Tuned XGBoost on Test Set ---
best_xgb = grid_search.best_estimator_
y_pred_xgb = best_xgb.predict(X_test_scaled)

print("\n🔹 Tuned XGBoost Classification Report 🔹")
print(classification_report(y_test, y_pred_xgb, target_names=le.classes_))

# --- 4️⃣ Feature Importance for Tuned XGBoost ---
xgb_importance = pd.Series(
    best_xgb.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x=xgb_importance.values, y=xgb_importance.index, palette='coolwarm')
plt.title("🔥 Tuned XGBoost - Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()


def predict_risk_dynamic(model, le, scaler):
    import pandas as pd

    print("\n🌾 --- Pest Risk Prediction System --- 🌾")
    print("Type 'exit' anytime to quit.\n")

    while True:
        region = input("Enter region (Tumkur/Gubbi/Tiptur/Madhugiri/Sira/Koratagere/Pavagada/Kunigal/Turuvekere): ")
        if region.lower() == 'exit':
            print("👋 Exiting... Stay green, Captain Manoj 🌱")
            break

        temperature = float(input("Enter temperature (°C): "))
        humidity = float(input("Enter humidity (%): "))
        rainfall = float(input("Enter rainfall (mm): "))
        soil_moisture = float(input("Enter soil moisture (%): "))
        soil_ph = float(input("Enter soil pH: "))
        crop_type = input("Enter crop type (Ragi/Maize/Tomato/Groundnut/Paddy/Sugarcane): ")
        crop_stage = input("Enter crop stage (Seedling/Vegetative/Flowering/Maturity): ")
        soil_type = input("Enter soil type (Red soil/Black soil/Clay/Sandy): ")

        # Prepare input data
        input_data = {
            'region': region,
            'temperature': temperature,
            'humidity': humidity,
            'rainfall': rainfall,
            'soil_moisture': soil_moisture,
            'soil_ph': soil_ph,
            'crop_type': crop_type,
            'crop_stage': crop_stage,
            'soil_type': soil_type
        }

        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])

        # One-hot encode categorical features
        input_encoded = pd.get_dummies(input_df)
        input_encoded = input_encoded.reindex(columns=X_train.columns, fill_value=0)

        # Scale
        input_scaled = scaler.transform(input_encoded)

        # Predict
        prediction = model.predict(input_scaled)[0]
        risk_level = le.inverse_transform([prediction])[0]

        # Message
        if risk_level.lower() == "high":
            action = "🚨 High risk! Apply pesticide DAILY."
        elif risk_level.lower() == "medium":
            action = "⚠️ Medium risk! Apply pesticide 2–3 times per week."
        else:
            action = "✅ Low risk. Apply pesticide weekly."

        print("\n🌱 Prediction Result 🌱")
        print(f"🧠 Predicted Pest Risk: {risk_level}")
        print(f"💡 Recommendation: {action}")
        print("-" * 50)

# ✅ Run interactively
predict_risk_dynamic(best_xgb, le, scaler)


