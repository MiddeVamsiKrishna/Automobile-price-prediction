# 🚗 Automobile Price Prediction

A machine learning project that estimates a car's price from its features, with a Streamlit web app.

**Live app:** add your Streamlit link here

## Problem
Predict `price` (a regression task) from 205 car records with 26 columns.

## Steps
1. **Data understanding:** column types, missing values, duplicates and target distribution
2. **Preprocessing:** imputation, IQR outlier capping, one-hot encoding and standard scaling, learned from training data only
3. **Base models:** six models compared with 5-fold cross-validation
4. **Fine-tuning:** randomized search on Random Forest and Gradient Boosting
5. **Synthetic data:** 1,000 rows made by interpolating similar training cars

## Base model results (cross-validation)
| Model | R² | MAE | RMSE |
|---|---|---|---|
| Random Forest | 0.892 | 1,704 | 2,501 |
| Gradient Boosting | 0.890 | 1,717 | 2,512 |
| Ridge | 0.869 | 1,825 | 2,684 |
| Linear Regression | 0.824 | 2,095 | 3,170 |
| Decision Tree | 0.810 | 2,186 | 3,280 |
| KNN | 0.803 | 2,161 | 3,369 |

## Final model: tuned Gradient Boosting
Test set of 41 cars: **R² 0.945**, **MAE 1,499**, **RMSE 2,091**

## Synthetic data results (same test set)
| Training data | R² | MAE | RMSE |
|---|---|---|---|
| Real only | 0.945 | 1,499 | 2,091 |
| Synthetic only | 0.945 | 1,352 | 2,079 |
| Real + Synthetic | 0.939 | 1,480 | 2,189 |

The test set is small, so these differences are not conclusive.

## Key features
Engine size is the most influential, followed by curb weight and horsepower.

## Project structure
```
├── app.py               # Streamlit app
├── preprocessing.py     # cleaning and outlier handling
├── requirements.txt
├── dataset/             # real and synthetic data
├── models/              # saved model and prepared data
└── *.ipynb              # notebooks for each step
```

## Run locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To run the notebooks, also install `matplotlib seaborn ipykernel`.

## Tools
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit