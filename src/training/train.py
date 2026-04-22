from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def prepare_data(df):

    X = df.drop("label", axis=1)
    y = df["label"]

    # ✅ ENCODING FIX (CRITICAL FOR XGBOOST)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, encoder


# -------------------------
# TRAIN MODELS
# -------------------------
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


def train_models(X_train, y_train):

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200),
        "SVM": SVC(kernel="rbf", probability=True),
        "XGBoost": XGBClassifier(eval_metric="mlogloss")
    }

    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models