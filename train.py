import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

def train():
    # Load preprocessed features
    df = pd.read_csv('data/features.csv')
    # Separate features and target
    X = df.drop(['YearMonth', 'target'], axis=1)
    y = df['target']

    # Temporal split: train up to 2015, test from 2016 onward
    train_idx = df['YearMonth'] < '2016-01'
    test_idx = df['YearMonth'] >= '2016-01'
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    r2 = model.score(X_test_scaled, y_test)
    print(f"Test R²: {r2:.4f}")

    # Save model and scaler
    joblib.dump(model, 'models/gold_rf_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    with open('models/feature_columns.txt', 'w') as f:
        f.write('\n'.join(X.columns.tolist()))

    print("Model and scaler saved in models/")

if __name__ == '__main__':
    train()

