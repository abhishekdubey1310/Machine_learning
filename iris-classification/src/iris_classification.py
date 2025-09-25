import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "iris.csv"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    target_col = "species" if "species" in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = X.columns.tolist()
    return X, y, feature_names

def train_decision_tree(X_train, y_train):
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    return dt

def train_logistic_regression(X_train, y_train):
    lr = LogisticRegression(max_iter=300)
    lr.fit(X_train, y_train)
    return lr

def evaluate_model(model, X_test, y_test, model_name="Model"):
    y_pred = model.predict(X_test)
    print(f"\n=== {model_name} ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

def save_tree_plot(model, feature_names, outpath=RESULTS_DIR / "decision_tree.png"):
    plt.figure(figsize=(12,8))
    plot_tree(model, feature_names=feature_names, class_names=model.classes_, filled=True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    print(f"Saved decision tree to {outpath}")

def main():
    X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    dt = train_decision_tree(X_train, y_train)
    evaluate_model(dt, X_test, y_test, "Decision Tree")
    save_tree_plot(dt, feature_names)

    lr = train_logistic_regression(X_train, y_train)
    evaluate_model(lr, X_test, y_test, "Logistic Regression")

if __name__ == "__main__":
    main()
