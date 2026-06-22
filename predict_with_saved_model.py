import pickle
import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    model_path = 'random_forest_model.pkl'
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f'Model file not found: {model_path}. Run run_car_price_prediction.py first.')

    df = pd.read_csv('CarPrice_DataSet.csv')
    if 'car_ID' in df.columns and 'CarName' in df.columns:
        df = df.drop(columns=['car_ID', 'CarName'])

    df = df.drop_duplicates()
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    X = df_encoded.drop(columns=['price'])
    y = df_encoded['price']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    sample = X_test.iloc[[0]]
    actual = y_test.iloc[0]
    prediction = model.predict(sample)[0]

    print('Loaded model from', model_path)
    print('Sample features:')
    print(sample.to_string(index=False))
    print(f'Actual price: {actual:.2f}')
    print(f'Predicted price: {prediction:.2f}')


if __name__ == '__main__':
    main()
