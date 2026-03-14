import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(path):

    df = pd.read_csv(path)

    df.drop('customerID', axis=1, inplace=True)

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    df.fillna(df.mean(numeric_only=True), inplace=True)

    encoder = LabelEncoder()

    for col in df.select_dtypes(include='object'):
        df[col] = encoder.fit_transform(df[col])

    X = df.drop('Churn', axis=1)
    y = df['Churn']

    return X, y