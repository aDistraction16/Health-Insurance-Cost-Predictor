import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


## --- Data Loading ---
def load_data(file_path):
    return pd.read_csv(file_path)

## --- Data Overview ---
def data_overview(df):
    print("First 5 rows of the dataset:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nStatistical Summary:")
    print(df.describe())

## --- Data Cleaning ---
def get_cleaned_dataframe(df):
    # Create a new DataFrame called 'cleaned_df' that can be used by other scripts. Data cleaning based on the findings from above methods.
    cleaned_df = df.copy()
    # Cleaning steps based on findings and using methods defined below:
    # Removing duplicate rows
    cleaned_df = check_duplicate_rows(cleaned_df)


    return cleaned_df

# --- Missing Values Check ---
def check_missing_values(df):
    missing_values = df.isnull().sum()
    print("\nMissing Values in Each Column:")
    print(missing_values[missing_values > 0] if missing_values.any() else "No missing values found.")
    has_missing_values = df.isnull().values.any()
    print(f"\nDoes the dataset have missing values? {'Yes' if has_missing_values else 'No'}")

# --- Duplicate Rows Check ---
def check_duplicate_rows(df):
    duplicate_count = df.duplicated().sum()
    print(f"\nNumber of duplicate rows: {duplicate_count}")
    if duplicate_count > 0:
        print("Duplicate rows:")
        print(df[df.duplicated(keep=False)])

        # remove duplicates
        df.drop_duplicates(inplace=True)
        print("Duplicate rows have been removed.")
    else:
        print("No duplicate rows found.")

    return df

# --- Check for inconsistent data entries ---
def check_inconsistent_data(df):
    # See all the unique variations and their counts
    for column in df.select_dtypes(include=['object']).columns:
        print(f"\nUnique values in column '{column}':")
        print(df[column].value_counts())

## --- Exploratory Data Analysis (EDA) ---
# --- Univariate Analysis ---
# Use histplot and boxplot to visualize distributions of numerical columns and countplot for categorical columns.
# Include descriptive statistics for numerical columns and value counts for categorical columns.
def plot_univariate_distributions(df):
    for column in df.columns:

        # if column is numerical
        if pd.api.types.is_numeric_dtype(df[column]):
            print(f"\nDescriptive statistics for column '{column}':")
            print(df[column].describe())

            # Plot histogram and boxplot for numerical columns
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            sns.histplot(df[column], kde=True)
            plt.title(f'Histogram of {column}')
            # Annotate histogram bars with values
            ax = plt.gca()
            for patch in ax.patches:
                height = patch.get_height()
                if height > 0:
                    ax.annotate(f'{int(height)}', 
                                (patch.get_x() + patch.get_width() / 2, height), 
                                ha='center', va='bottom', fontsize=8)

            plt.subplot(1, 2, 2)
            sns.boxplot(x=df[column])
            plt.title(f'Boxplot of {column}')
            plt.show()

        # if column is categorical
        elif pd.api.types.is_object_dtype(df[column]):
            print(f"\nValue counts for column '{column}':")
            print(df[column].value_counts())

            # Plot countplot for categorical columns as vertical bar chart
            plt.figure(figsize=(6, 4))
            sns.countplot(x=df[column], order=df[column].value_counts().index)
            plt.title(f'Countplot of {column}')
            plt.xlabel(column)
            plt.ylabel('Count')
            plt.xticks(rotation=45)
            plt.show()

# --- Bivariate Analysis ---
# Categorical vs Numerical: Use boxplots to compare distributions of numerical columns across categories.
# Numerical vs Numerical: Use scatter plots to visualize relationships between pairs of numerical columns.
def plot_bivariate_distributions(df):
    numerical_cols = df.select_dtypes(include=['number']).columns
    categorical_cols = df.select_dtypes(include=['object']).columns

    # Categorical vs Numerical
    for cat_col in categorical_cols:
        for num_col in numerical_cols:
            plt.figure(figsize=(6, 4))
            sns.boxplot(x=df[cat_col], y=df[num_col])
            plt.title(f'Boxplot of {num_col} by {cat_col}')
            plt.xlabel(cat_col)
            plt.ylabel(num_col)
            plt.xticks(rotation=45)
            plt.show()

    # Numerical vs Numerical
    for i in range(len(numerical_cols)):
        for j in range(i + 1, len(numerical_cols)):
            plt.figure(figsize=(6, 4))
            sns.scatterplot(x=df[numerical_cols[i]], y=df[numerical_cols[j]])
            plt.title(f'Scatter plot of {numerical_cols[i]} vs {numerical_cols[j]}')
            plt.xlabel(numerical_cols[i])
            plt.ylabel(numerical_cols[j])
            plt.show()

# --- Multivariate Analysis ---
# Use Scatterplot of age vs. charges colored by smoker status.
def plot_multivariate_distributions(df):
    if 'age' in df.columns and 'charges' in df.columns and 'smoker' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='age', y='charges', hue='smoker')
        plt.title('Scatter plot of Age vs Charges colored by Smoker Status')
        plt.xlabel('Age')
        plt.ylabel('Charges')
        plt.show()
    else:
        print("Required columns for multivariate analysis not found in the dataframe.")

## --- Feature Engineering ---
# Target Variable: charges
# Predictive features: age,bmi,children,smoker,region,sex
# Highly influential features: age,smoker,bmi
def feature_engineering(df):
    df_fe = df.copy()
    #Step 1: Convert categorical variables into numerical format using one-hot encoding.
    df_fe = pd.get_dummies(df_fe, columns=['smoker', 'region', 'sex'], drop_first=True) # Avoid dummy variable trap
    print ("\nAfter One-Hot Encoding:")
    print (df_fe.head())

    #Step 2: Separate features(X) and target variable(y)
    X = df_fe.drop('charges', axis=1)
    y = df_fe['charges']

    # Display the features and target variable
    print("\nFeatures (X):")
    print(X.head())
    print("\nTarget Variable (y):")
    print(y.head())

    return X, y

## --- Model Building and Evaluation ---
def model_building_and_evaluation(X, y):
    # Step 1:Split the data into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 2: Choose and initialize the model
    # n_estimators is the number of trees in the forest. 100 is a good starting point.
    # random_state ensures you get the same results every time you run the code.
    model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

    # Step 3: Train the model
    model.fit(X_train, y_train)
    print("\nGradient Boosting Model Training Completed.")

    # Step 4: Make predictions and evaluate
    y_pred = model.predict(X_test)
    # Evaluate the Model
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Print Key Evaluation Metrics
    print("\nModel Evaluation Metrics:")
    print(f"Mean Absolute Error (MAE): {mae}")
    print(f"Mean Squared Error (MSE): {mse}")
    print(f"Root Mean Squared Error (RMSE): {rmse}")
    print(f"R-squared (R2): {r2}")

    # Show Key Evaluation Visualizations (scatter plot of actual vs predicted values)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.7)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # Diagonal line
    plt.xlabel('Actual Charges')
    plt.ylabel('Predicted Charges')
    plt.title('Actual vs Predicted Charges')
    plt.show()


# --- Main Execution ---
if __name__ == "__main__":
    # Load the dataset
    df = load_data("insurance.csv")
    
    # Perform data overview
    data_overview(df)
    
    # Check for missing values
    check_missing_values(df)

    # Check for duplicate rows
    check_duplicate_rows(df)

    # Check for inconsistent data entries
    check_inconsistent_data(df)

    # Get cleaned dataframe
    cleaned_df = get_cleaned_dataframe(df)
    print("\nCleaned DataFrame:")
    print("-" * 40)
    print(cleaned_df.head())
    print("\nCleaned DataFrame Info:")
    print(cleaned_df.info())
    print("\nCleaned DataFrame Statistical Summary:")
    print(cleaned_df.describe())


    ## EDA - Univariate Analysis
    #plot_univariate_distributions(cleaned_df)

    ## EDA - Bivariate Analysis
    #plot_bivariate_distributions(cleaned_df)

    ## EDA - Multivariate Analysis
    #plot_multivariate_distributions(cleaned_df)

    # Feature Engineering
    X, y = feature_engineering(cleaned_df)

    # Model Building and Evaluation
    model_building_and_evaluation(X, y)