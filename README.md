# ML Capstone Portfolio

Individual machine learning capstone portfolio by **Hadin Shaikh** ([GitHub](https://github.com/Hadin-shaikh)) for **DATA110: Intro to Machine Learning (Summer A Batch)**.

## Repository Structure

```
ml-capstone-portfolio/
├── 01-fun-level/
│   └── hangman.ipynb
├── 02-intermediate-stock-prediction/
│   └── stock_price_forecasting.ipynb
├── 03-advanced-recession-prediction/
│   ├── data/
│   │   ├── fred_md_current.csv
│   │   ├── nber_recessions.csv
│   │   ├── prepare_dataset.py
│   │   └── us_macro_recession_dataset.csv
│   ├── figures/
│   │   └── test_probabilities.png
│   ├── recession_prediction.ipynb
│   ├── results_static.csv
│   ├── requirements.txt
│   └── README.md
├── Hadin_Shaikh_ML_Capstone_Submission.html
└── Hadin_Shaikh_ML_Capstone_Submission.pdf
```

## Projects

1. **Fun / Foundational (`01-fun-level/hangman.ipynb`):** Console-based Hangman word-guessing game in Python with 7 ASCII stages, 6 tries, input validation, and loop state tracking.
2. **Intermediate (`02-intermediate-stock-prediction/stock_price_forecasting.ipynb`):** NIFTY 50 daily closing price forecasting using `ARIMA(5, 1, 0)` with ADF stationarity testing and `MAE`, `MSE`, `RMSE` evaluation.
3. **Advanced (`03-advanced-recession-prediction/recession_prediction.ipynb`):** Predicting US recessions 12 months ahead using offline FRED-MD + NBER data, 8 macroeconomic features, and a strict 12-month-gap chronological split comparing Constant-Rate Baseline, Logistic Regression (`C=0.1`), and shallow Random Forest (`max_depth=4`).
