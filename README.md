# 🩺 Health Insurance Cost Predictor

A machine learning project that predicts health insurance costs based on personal information using gradient boosting regression. The project includes an interactive Streamlit dashboard for real-time predictions.

![Streamlit Dashboard](streamlit_dashboard_screenshot.png)

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Technologies Used](#technologies-used)

## 🎯 Overview

This project analyzes health insurance data to build a predictive model that estimates annual medical charges based on individual characteristics such as:
- Age
- Sex
- Body Mass Index (BMI)
- Number of children
- Smoking status
- Geographic region

The model uses **Gradient Boosting Regression** to provide accurate cost predictions and includes a user-friendly web interface built with Streamlit.

## ✨ Features

- **Data Exploration & Analysis**: Comprehensive exploratory data analysis with visualizations
- **Machine Learning Pipeline**: Automated data preprocessing, feature engineering, and model training
- **Interactive Dashboard**: Real-time predictions through a Streamlit web interface
- **Model Evaluation**: Performance metrics and validation
- **Prediction API**: Easy-to-use prediction functionality

## 📊 Dataset

The project uses a health insurance dataset containing 1,338 records with the following features:

| Feature  | Type        | Description                           |
|----------|-------------|---------------------------------------|
| age      | Numerical   | Age of the primary beneficiary        |
| sex      | Categorical | Gender (male/female)                  |
| bmi      | Numerical   | Body Mass Index                       |
| children | Numerical   | Number of dependents                  |
| smoker   | Categorical | Smoking status (yes/no)               |
| region   | Categorical | Geographic region (4 US regions)     |
| charges  | Numerical   | Annual medical charges (target)       |

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/health-insurance-cost-predictor.git
   cd health-insurance-cost-predictor
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Usage

### Running the Streamlit Dashboard

Launch the interactive web application:
```bash
streamlit run dashboard.py
```

The dashboard will open in your default web browser at `http://localhost:8501`.

### Data Exploration

Run the exploration script to analyze the dataset:
```bash
python exploration.py
```

### Training the Model

Use the pipeline script for model training:
```python
from pipeline import load_and_clean_data, train_model

# Load and prepare data
df = load_and_clean_data()

# Train the model
model, feature_columns, X_test, y_test = train_model(df)
```

## 📁 Project Structure

```
health-insurance-cost-predictor/
│
├── 📄 insurance.csv          # Dataset
├── 📄 exploration.py         # Data exploration and analysis
├── 📄 pipeline.py           # ML pipeline (data processing & training)
├── 📄 dashboard.py          # Streamlit web application
├── 📄 requirements.txt      # Python dependencies
├── 📄 README.md            # Project documentation
├── 📄 .gitignore           # Git ignore file
└── 📁 __pycache__/         # Python cache files
```

## 📈 Model Performance

The Gradient Boosting Regressor model achieves:
- **Algorithm**: Gradient Boosting Regression
- **Training Strategy**: 80/20 train-test split
- **Cross-validation**: Implemented for robust performance evaluation
- **Feature Engineering**: One-hot encoding for categorical variables

### Key Model Parameters:
- `n_estimators`: 100
- `learning_rate`: 0.1
- `max_depth`: 3
- `random_state`: 42

## 🛠 Technologies Used

- **Python 3.x**: Core programming language
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Machine learning library
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualizations
- **Seaborn & Matplotlib**: Statistical data visualization
- **NumPy**: Numerical computing

## 🎯 Key Features of the Dashboard

- **Interactive Input**: Sliders and dropdowns for user-friendly data entry
- **Real-time Predictions**: Instant cost estimates based on input parameters
- **Model Performance Metrics**: Display of model accuracy and evaluation metrics
- **Data Visualizations**: Charts and graphs showing data insights
- **Responsive Design**: Works on desktop and mobile devices