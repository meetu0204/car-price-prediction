import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    df = pd.read_csv("CarPrice_DataSet.csv")
    print("Dataset Shape:", df.shape)
    print("Missing Values:", df.isnull().sum().sum())

    if "car_ID" in df.columns and "CarName" in df.columns:
        df = df.drop(columns=["car_ID", "CarName"])

    print("Duplicate Rows:", df.duplicated().sum())
    df = df.drop_duplicates()
    print("New shape after dropping duplicates:", df.shape)

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    print("Dataset shape after encoding:", df_encoded.shape)

    X = df_encoded.drop(columns=["price"])
    y = df_encoded["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf_model = RandomForestRegressor(random_state=42, n_jobs=1)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_r2 = r2_score(y_test, rf_preds)
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))

    print("Random Forest:")
    print(f"  R² Score: {rf_r2:.3f}")
    print(f"  MAE: {rf_mae:.2f}")
    print(f"  RMSE: {rf_rmse:.2f}")

    gb_model = GradientBoostingRegressor(random_state=42, n_iter_no_change=5)
    gb_model.fit(X_train, y_train)
    gb_preds = gb_model.predict(X_test)
    gb_r2 = r2_score(y_test, gb_preds)
    gb_mae = mean_absolute_error(y_test, gb_preds)
    gb_rmse = np.sqrt(mean_squared_error(y_test, gb_preds))

    print("Gradient Boosting:")
    print(f"  R² Score: {gb_r2:.3f}")
    print(f"  MAE: {gb_mae:.2f}")
    print(f"  RMSE: {gb_rmse:.2f}")

    importances = pd.Series(rf_model.feature_importances_, index=X_train.columns)
    top_features = importances.sort_values(ascending=False).head(5)
    print("Top 5 Features:")
    print(top_features.to_string())

    top5_cols = top_features.index.tolist()
    X_train_top5 = X_train[top5_cols]
    X_test_top5 = X_test[top5_cols]
    rf_top5 = RandomForestRegressor(random_state=42, n_jobs=1)
    rf_top5.fit(X_train_top5, y_train)
    y_pred_top5 = rf_top5.predict(X_test_top5)

    r2_top5 = r2_score(y_test, y_pred_top5)
    mae_top5 = mean_absolute_error(y_test, y_pred_top5)
    rmse_top5 = np.sqrt(mean_squared_error(y_test, y_pred_top5))

    print("Random Forest (Top 5 Features):")
    print(f"  R² Score: {r2_top5:.3f}")
    print(f"  MAE: {mae_top5:.2f}")
    print(f"  RMSE: {rmse_top5:.2f}")

    comparison = pd.DataFrame({
        'Model': ['RF Full', 'RF Top 5'],
        'R2': [rf_r2, r2_top5],
        'MAE': [rf_mae, mae_top5],
        'RMSE': [rf_rmse, rmse_top5]
    })
    print("\nComparison:")
    print(comparison.to_string(index=False))

    comparison.plot(x='Model', y=['R2', 'MAE', 'RMSE'], kind='bar', figsize=(10, 6))
    plt.title('Model Comparison')
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    print('Saved model_comparison.png')

    with open('random_forest_model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    print('Saved random_forest_model.pkl')

    with open('model_columns.pkl', 'wb') as f:
        pickle.dump(X_train.columns.tolist(), f)
    print('Saved model_columns.pkl')


if __name__ == '__main__':
    main()
