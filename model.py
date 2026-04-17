import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pickle

def load_and_clean_data():
    df = pd.read_csv('data/train.csv')
    
    # Numerical columns ki missing values fill karo
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    
    # Categorical columns ki missing values fill karo
    cat_cols = df.select_dtypes(include=['object']).columns
    df[cat_cols] = df[cat_cols].fillna('None')
    
    return df

def feature_engineering(df):
    # Label encoding categorical columns
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    
    # Features aur target alag karo
    X = df.drop(['SalePrice', 'Id'], axis=1)
    y = df['SalePrice']
    
    return X, y

def train_model():
    df = load_and_clean_data()
    X, y = feature_engineering(df)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Random Forest Model
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Accuracy check
    y_pred = rf_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"R2 Score: {r2:.4f}")
    print(f"RMSE: {rmse:.2f}")
    
    # Model save karo
    with open('model.pkl', 'wb') as f:
        pickle.dump(rf_model, f)
    
    with open('columns.pkl', 'wb') as f:
        pickle.dump(X.columns.tolist(), f)
    
    print("Model saved!")
    return rf_model, X.columns.tolist()

if __name__ == "__main__":
    train_model()