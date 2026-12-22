# Week 2 – Supervised Learning (Regression & Classification)

This project covers the Week 2 assignments and Mini Project 2 from the supplied instructions.

## Included work

1. **House Price Prediction (Regression):** trains Linear Regression using the Kaggle House Prices training dataset, predicts `SalePrice`, prints MSE and R², and saves an Actual vs Predicted plot.
2. **Titanic Survival Classification:** trains Logistic Regression, Decision Tree, and KNN; prints model accuracy, a confusion matrix and classification report; tests different Decision Tree `max_depth` values and saves plots.

## Folder structure

```text
week2_complete/
├── assignments/
│   ├── 01_house_price_prediction.py
│   └── 02_titanic_classification.py
├── data/
│   ├── house_prices_train.csv
│   └── titanic_train.csv
├── outputs/                 # created automatically when scripts run
├── requirements.txt
└── README.md
```

## Run in VS Code (Windows)

Open the `week2_complete` folder in VS Code. Open Terminal → New Terminal and run:

```powershell
python -m pip install -r requirements.txt
python assignments/01_house_price_prediction.py
python assignments/02_titanic_classification.py
```

Run the commands from the project root (the folder containing `README.md`).

## Datasets

The two `train.csv` files are from the Kaggle House Prices and Titanic competitions. The scripts use only the training CSVs and make their own train/test split for evaluation. The Kaggle test CSVs are not required for these assignments.
