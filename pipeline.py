import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

def load_and_clean_data(file_path="insurance.csv"):
    """Loads and cleans the insurance dataset."""
    df = pd.read_csv(file_path)
    # Perform any cleaning, like dropping duplicates if they existed
    df.drop_duplicates(inplace=True)
    return df

def feature_engineer(df):
    """Converts categorical data to a numerical format for the model."""
    df_model = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)
    return df_model

def train_model(df):
    """
    Takes a clean dataframe, performs feature engineering, and returns a trained model.
    """
    # 1. Feature Engineering
    df_model = feature_engineer(df)
    
    # 2. Separate features (X) and target (y)
    X = df_model.drop('charges', axis=1)
    y = df_model['charges']
    
    # 3. Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Initialize and train the model
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    
    # We return everything needed by the app
    return model, X.columns, X_test, y_test
