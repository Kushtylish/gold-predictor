import joblib
import numpy as np

class GoldPredictor:
    def __init__(self, model_path='models/gold_rf_model.pkl',
                 scaler_path='models/scaler.pkl',
                 feature_cols_path='models/feature_columns.txt'):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        with open(feature_cols_path, 'r') as f:
            self.feature_cols = [line.strip() for line in f.readlines()]

    def predict(self, gold_returns, oil_returns):
        """
        gold_returns : list of 12 monthly returns, oldest first (t-12 ... t-1)
        oil_returns  : same length and order
        Returns predicted next month's gold return (%).
        """
        if len(gold_returns) != 12 or len(oil_returns) != 12:
            raise ValueError("Both lists must have exactly 12 values")

        # Reverse to match lag order: lag_1 = most recent
        gold_lags = gold_returns[::-1]   # now [r(t-1), r(t-2), ..., r(t-12)]
        oil_lags = oil_returns[::-1]
        feature_vector = gold_lags + oil_lags

        feature_array = np.array(feature_vector).reshape(1, -1)
        scaled = self.scaler.transform(feature_array)
        pred = self.model.predict(scaled)[0]
        return pred

# For testing
if __name__ == '__main__':
    predictor = GoldPredictor()
    # Dummy example
    gold_returns = [0.5] * 12
    oil_returns = [0.3] * 12
    pred = predictor.predict(gold_returns, oil_returns)
    print(f"Predicted next gold return: {pred:.2f}%")
