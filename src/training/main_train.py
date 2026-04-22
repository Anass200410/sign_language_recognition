import pandas as pd
import joblib

from data_cleaning import clean_data
from visualization import plot_class_distribution, plot_feature_example
from train import prepare_data, train_models
from evaluation import evaluate


# -------------------------
# 1. LOAD DATA
# -------------------------
df = pd.read_csv("../../data/final_dataset/dataset.csv")

# -------------------------
# 2. CLEAN DATA
# -------------------------
df = clean_data(df)

# -------------------------
# 3. VISUALIZATION
# -------------------------
plot_class_distribution(df)
plot_feature_example(df)

# -------------------------
# 4. PREPARE DATA (WITH ENCODER)
# -------------------------
X_train, X_test, y_train, y_test, scaler, encoder = prepare_data(df)

# -------------------------
# 5. TRAIN MODELS
# -------------------------
models = train_models(X_train, y_train)

# -------------------------
# 6. EVALUATE + SELECT BEST MODEL
# -------------------------
results = {}
best_model = None
best_score = 0
best_name = ""

for name, model in models.items():

    acc = evaluate(model, X_test, y_test, name)
    results[name] = acc

    if acc > best_score:
        best_score = acc
        best_model = model
        best_name = name

print("\nBEST MODEL:", best_name, best_score)

# -------------------------
# 7. SAVE EVERYTHING
# -------------------------
joblib.dump(best_model, "../../models/best_model.pkl")
joblib.dump(scaler, "../../models/scaler.pkl")
joblib.dump(encoder, "../../models/label_encoder.pkl")

print("Model, scaler, encoder saved successfully!")