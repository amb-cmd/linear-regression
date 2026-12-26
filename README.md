# Task 6: Linear Regression from Scratch

Implemented linear regression from scratch using NumPy and Gradient Descent on the California Housing dataset, and compared it with `scikit-learn`'s `LinearRegression`.

## What I Did
- Loaded the California Housing dataset (8 features predicting median house value in $100k units).
- Split the data 80/20 into training and test sets (`random_state=42`).
- Used `StandardScaler` fit only on the training data (`fit_transform` on train, `transform` on test) so test data doesn't leak into training.
- Wrote a `LinearRegressionScratch` class using NumPy with the standard prediction (`y = Xw + b`), MSE loss, and gradient descent update loop (`lr = 0.05`, `1000` iterations).
- Tested different learning rates (`0.001`, `0.01`, `0.05`, `0.1`) and compared unscaled vs. scaled training.
- Trained `sklearn.linear_model.LinearRegression` on the same scaled data and compared both on the test set.

## Results

| Metric | NumPy (Gradient Descent) | Scikit-Learn |
| :--- | :---: | :---: |
| MSE | 0.555998 | 0.555892 |
| MAE | 0.533165 | 0.533200 |
| R² | 0.575706 | 0.575788 |

## Observations
- Both models gave almost the exact same results on the test set (within ~0.0001). Scikit-learn solves it directly using math (OLS), while my NumPy version gets there step by step using gradient descent.
- Since house prices are in $100k units, an MAE of ~0.533 means the predictions are off by around $53,300 on average.
- R² came out to ~0.576, so a straight-line model explains about 57.6% of the variance in house prices.
- **Learning rate:** `0.001` was way too slow to converge in 500 iterations, while `0.05` and `0.1` dropped quickly and leveled off. Going too high causes it to overshoot instead of settling.
- **Feature scaling:** Without `StandardScaler`, features with huge numbers like `Population` blew up the gradients. In just 5 iterations at `lr = 0.05`, the unscaled MSE jumped from `5.63` to `3.96e+44` and triggered a floating-point overflow. With scaling, it dropped smoothly to `0.5179` on the training set.

## Running the Code
```bash
pip install numpy matplotlib scikit-learn
python linear_regression.py
