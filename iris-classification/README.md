# Iris Classification

This repo trains Decision Tree and Logistic Regression models on the Iris dataset.

## Repo structure
```
iris-classification/
├── data/                  # iris.csv dataset
├── src/
│   └── iris_classification.py
├── results/               # decision_tree.png saved here
├── notebooks/
├── requirements.txt
├── README.md
└── .gitignore
```

## How to run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the classification script:
```bash
python src/iris_classification.py
```

This prints evaluation reports and saves a decision tree plot in `results/decision_tree.png`.
