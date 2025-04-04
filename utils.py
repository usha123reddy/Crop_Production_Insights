import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_curve, auc, r2_score, mean_squared_error
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer

@st.cache_data
def load_data(file_path):
    """
    Load and preprocess the agricultural data from a CSV file.
    
    Parameters:
    file_path (str or file-like object): Path to the CSV file or uploaded file object
    
    Returns:
    pd.DataFrame: Preprocessed dataframe
    """
    try:
        # Load the CSV file
        df = pd.read_csv(file_path)
        
        # Clean column names - remove leading/trailing spaces
        df.columns = df.columns.str.strip()
        
        # Clean string values in the dataframe
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].str.strip()
        
        # Convert numeric columns that might be strings to float
        numeric_cols = [col for col in df.columns if any(x in col for x in ['Area', 'Production', 'Yield'])]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '').str.replace('"', ''), errors='coerce')
        
        # Ensure 'Year' is a string for consistent handling
        df['Year'] = df['Year'].astype(str)
        
        return df
    
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return pd.DataFrame()

def filter_data(df, states=None, districts=None, years=None):
    """
    Filter the dataframe based on selected states, districts, and years.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    states (list): Selected states
    districts (list): Selected districts
    years (list): Selected years
    
    Returns:
    pd.DataFrame: Filtered dataframe
    """
    filtered_df = df.copy()
    
    # Apply filters
    if states and len(states) > 0:
        filtered_df = filtered_df[filtered_df['State'].isin(states)]
    
    if districts and len(districts) > 0:
        filtered_df = filtered_df[filtered_df['District'].isin(districts)]
    
    if years and len(years) > 0:
        filtered_df = filtered_df[filtered_df['Year'].isin(years)]
    
    return filtered_df

def get_summary_stats(df, columns):
    """
    Generate summary statistics for specified columns.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    columns (list): Columns to summarize
    
    Returns:
    pd.DataFrame: Summary statistics
    """
    # Select only numeric columns from the provided list
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cols_to_summarize = [col for col in columns if col in numeric_cols]
    
    if not cols_to_summarize:
        return pd.DataFrame()
    
    # Generate summary statistics
    summary = df[cols_to_summarize].describe()
    
    # Add additional useful metrics
    for col in cols_to_summarize:
        if col in df.columns:
            summary.loc['sum', col] = df[col].sum()
            summary.loc['median', col] = df[col].median()
            summary.loc['mode', col] = df[col].mode().iloc[0] if not df[col].mode().empty else np.nan
            summary.loc['variance', col] = df[col].var()
            summary.loc['skewness', col] = df[col].skew()
            summary.loc['kurtosis', col] = df[col].kurtosis()
    
    return summary

def prepare_data_for_prediction(df, target_crop, target_column_type='Yield', prediction_type='regression'):
    """
    Prepare data for crop prediction using machine learning.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    target_crop (str): Target crop for prediction
    target_column_type (str): Type of prediction (Area, Production, or Yield)
    prediction_type (str): regression or classification
    
    Returns:
    tuple: (X, y, feature_names, categorical_features)
    """
    # Find the target column
    target_col = [col for col in df.columns if target_column_type in col and target_crop in col]
    
    if not target_col:
        return None, None, None, None
    
    target_col = target_col[0]
    
    # Create a copy to avoid modifying the original dataframe
    model_df = df.copy()
    
    # Extract year from 'Year' column (which might be in format '2013 - 2014')
    model_df['Year_Numeric'] = model_df['Year'].apply(lambda x: int(x.split(' - ')[0]) if ' - ' in x else int(x))
    
    # Define features
    categorical_features = ['State', 'District']
    numeric_features = ['Year_Numeric']
    
    # Add season information
    if 'Kharif' in target_col:
        model_df['Season'] = 'Kharif'
        categorical_features.append('Season')
    elif 'Rabi' in target_col:
        model_df['Season'] = 'Rabi'
        categorical_features.append('Season')
    
    # Get all features
    all_features = categorical_features + numeric_features
    
    # Prepare X and y
    X = model_df[all_features].copy()
    y = model_df[target_col].copy()
    
    # Handle missing values in target
    X = X[~y.isna()]
    y = y[~y.isna()]
    
    # For classification, convert the target variable to binary
    if prediction_type == 'classification':
        # Convert target to binary (above median = 1, below median = 0)
        median_value = y.median()
        y = (y > median_value).astype(int)
    
    return X, y, all_features, categorical_features

def train_random_forest_model(X, y, categorical_features, prediction_type='regression'):
    """
    Train a Random Forest model for crop prediction.
    
    Parameters:
    X (pd.DataFrame): Feature dataframe
    y (pd.Series): Target variable
    categorical_features (list): List of categorical feature names
    prediction_type (str): regression or classification
    
    Returns:
    tuple: (model, X_train, X_test, y_train, y_test, metrics)
    """
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    
    # Create preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, [col for col in X.columns if col not in categorical_features]),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    # Create the model pipeline
    if prediction_type == 'regression':
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
        ])
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'r2_score': r2_score(y_test, y_pred),
            'mean_squared_error': mean_squared_error(y_test, y_pred),
            'root_mean_squared_error': np.sqrt(mean_squared_error(y_test, y_pred))
        }
        
    else:  # classification
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'roc_curve': roc_curve(y_test, y_pred_proba),
            'auc': auc(roc_curve(y_test, y_pred_proba)[0], roc_curve(y_test, y_pred_proba)[1])
        }
    
    return model, X_train, X_test, y_train, y_test, metrics

def generate_roc_curve_plot(metrics):
    """
    Generate a ROC curve plot for classification results.
    
    Parameters:
    metrics (dict): Dictionary containing ROC curve data
    
    Returns:
    matplotlib.figure.Figure: ROC curve plot
    """
    fpr, tpr, _ = metrics['roc_curve']
    roc_auc = metrics['auc']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc="lower right")
    
    return fig

def get_feature_importance(model, feature_names, limit=10):
    """
    Get the feature importance from a trained model.
    
    Parameters:
    model (Pipeline): Trained model
    feature_names (list): List of feature names
    limit (int): Maximum number of features to display
    
    Returns:
    pd.DataFrame: Dataframe with feature importances
    """
    # Extract the model from the pipeline
    if hasattr(model, 'named_steps'):
        if 'regressor' in model.named_steps:
            rf_model = model.named_steps['regressor']
        elif 'classifier' in model.named_steps:
            rf_model = model.named_steps['classifier']
        else:
            return pd.DataFrame()
    else:
        rf_model = model
    
    # Get preprocessor to extract column names after one-hot encoding
    preprocessor = model.named_steps['preprocessor']
    
    # Get transformed feature names
    transformed_features = []
    
    # Handle numeric features
    numeric_features = [col for col in feature_names if col not in preprocessor.transformers_[1][2]]
    transformed_features.extend(numeric_features)
    
    # Handle categorical features (one-hot encoded)
    categorical_features = preprocessor.transformers_[1][2]
    for cat_feature in categorical_features:
        categories = preprocessor.transformers_[1][1].named_steps['onehot'].categories_
        for i, cat in enumerate(categorical_features):
            if len(categories) > i:  # Check if there's a corresponding category set
                transformed_features.extend([f"{cat}_{c}" for c in categories[i]])
    
    # Get feature importances
    importances = rf_model.feature_importances_
    
    # Create a DataFrame with feature importances
    if len(importances) == len(transformed_features):
        importance_df = pd.DataFrame({
            'Feature': transformed_features,
            'Importance': importances
        })
    else:
        # If there's a mismatch, create a simplified version
        importance_df = pd.DataFrame({
            'Feature': [f"Feature_{i}" for i in range(len(importances))],
            'Importance': importances
        })
    
    # Sort by importance and limit the number of features
    importance_df = importance_df.sort_values('Importance', ascending=False).head(limit)
    
    return importance_df
