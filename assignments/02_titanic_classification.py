"""
Week 2 Assignment 2: Titanic Survival Classification
Models: Logistic Regression, Decision Tree, and K-Nearest Neighbors (KNN)
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "titanic_train.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def make_preprocessor():
    numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    categorical_features = ["Sex", "Embarked"]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X = data[features]
    y = data["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }
    fitted = {}
    print("\\nTITANIC SURVIVAL CLASSIFICATION")
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        fitted[name] = (pipeline, predicted)
        print(f"{name} accuracy: {accuracy_score(y_test, predicted):.4f}")

    logistic_model, logistic_pred = fitted["Logistic Regression"]
    print("\\nLogistic Regression - Confusion Matrix:")
    print(confusion_matrix(y_test, logistic_pred))
    print("\\nClassification Report:")
    print(classification_report(y_test, logistic_pred, zero_division=0))

    ConfusionMatrixDisplay.from_predictions(y_test, logistic_pred)
    plt.title("Titanic - Logistic Regression Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "titanic_logistic_confusion_matrix.png", dpi=150)
    plt.close()

    depths = [1, 2, 3, 4, 5, 6, 8, 10, None]
    depth_scores = []
    for depth in depths:
        tree = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
        ])
        tree.fit(X_train, y_train)
        score = accuracy_score(y_test, tree.predict(X_test))
        depth_scores.append(score)
        print(f"Decision Tree max_depth={depth}: accuracy={score:.4f}")

    labels = [str(d) if d is not None else "None" for d in depths]
    plt.figure(figsize=(8, 5))
    plt.plot(labels, depth_scores, marker="o")
    plt.xlabel("Decision Tree max_depth")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree Accuracy for Different max_depth Values")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree_depth_comparison.png", dpi=150)
    plt.close()

    print("\\nPlots saved in the outputs folder.")

if __name__ == "__main__":
    main()
