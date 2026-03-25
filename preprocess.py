import pandas as pd

def load_and_preprocess(gold_path, oil_path):
    # Load and align data
    gold = pd.read_csv(gold_path, parse_dates=['Date'])
    oil = pd.read_csv(oil_path, parse_dates=['Date'])
    gold['YearMonth'] = gold['Date'].dt.to_period('M')
    oil['YearMonth'] = oil['Date'].dt.to_period('M')
    gold_monthly = gold.groupby('YearMonth')['Price'].first().reset_index()
    oil_monthly = oil.groupby('YearMonth')['Price'].first().reset_index()
    merged = pd.merge(gold_monthly, oil_monthly, on='YearMonth', suffixes=('_gold', '_oil'))
    merged = merged.sort_values('YearMonth')

    # Compute returns (% change)
    merged['gold_return'] = merged['Price_gold'].pct_change() * 100
    merged['oil_return'] = merged['Price_oil'].pct_change() * 100

    # Keep from 1970 onward
    merged = merged[merged['YearMonth'] >= '1970-01'].reset_index(drop=True)
    return merged

def create_features(df, lookback=12):
    # Create lag features and target
    result = df.copy()
    for lag in range(1, lookback + 1):
        result[f'gold_lag_{lag}'] = result['gold_return'].shift(lag)
        result[f'oil_lag_{lag}'] = result['oil_return'].shift(lag)
    result['target'] = result['gold_return'].shift(-1)
    result = result.dropna().reset_index(drop=True)

    feature_cols = [f'gold_lag_{i}' for i in range(1, lookback + 1)] + \
                   [f'oil_lag_{i}' for i in range(1, lookback + 1)]
    return result[['YearMonth'] + feature_cols + ['target']], feature_cols

if __name__ == '__main__':
    merged = load_and_preprocess('data/gold monthly.csv', 'data/oil monthly.csv')
    features_df, _ = create_features(merged)
    features_df.to_csv('data/features.csv', index=False)
    print("Preprocessing complete. Features saved to data/features.csv")

