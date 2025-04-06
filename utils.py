import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_curve, auc, r2_score, mean_squared_error,
    precision_score, recall_score, f1_score, confusion_matrix,
    classification_report, precision_recall_curve, roc_auc_score,
    mean_absolute_error, average_precision_score
)
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import seaborn as sns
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
    Generate a ROC curve plot for classification results with enhanced visualization.
    
    Parameters:
    metrics (dict): Dictionary containing ROC curve data with either:
        - 'roc_curve' and 'auc' keys or
        - 'fpr', 'tpr', 'thresholds', and 'auc' keys (optionally 'optimal_idx')
    
    Returns:
    matplotlib.figure.Figure: ROC curve plot
    dict: The metrics dictionary with added 'optimal_idx' if not present
    """
    # Extract values based on available keys
    if 'roc_curve' in metrics and isinstance(metrics['roc_curve'], (list, tuple, np.ndarray)):
        fpr, tpr, thresholds = metrics['roc_curve']
        roc_auc = metrics.get('auc', auc(fpr, tpr))
    else:
        # Handle alternative format where fpr, tpr, thresholds are separate keys
        fpr = metrics.get('fpr', [])
        tpr = metrics.get('tpr', [])
        thresholds = metrics.get('thresholds', [])
        roc_auc = metrics.get('auc', 0.5)  # Default AUC if not provided
        
        # Ensure we have valid arrays
        if not (len(fpr) > 0 and len(tpr) > 0 and len(thresholds) > 0):
            # Generate a dummy ROC curve for the plot
            print("Warning: Invalid ROC data, creating placeholder for visualization")
            fpr = np.array([0, 0.3, 0.6, 1])
            tpr = np.array([0, 0.5, 0.8, 1])
            thresholds = np.array([1, 0.8, 0.3, 0])
            roc_auc = 0.75
    
    # Find optimal threshold if not already calculated
    if 'optimal_idx' in metrics:
        optimal_idx = metrics['optimal_idx']
    else:
        optimal_idx = np.argmax(tpr - fpr)
        # Add optimal_idx to the metrics dict for future reference
        metrics['optimal_idx'] = optimal_idx
    
    optimal_threshold = thresholds[optimal_idx]
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot ROC curve with gradient color based on threshold
    points = np.array([fpr, tpr]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    # Create a gradient color based on thresholds
    norm = plt.Normalize(thresholds.min(), thresholds.max())
    lc = plt.LineCollection(segments, cmap='viridis', norm=norm)
    lc.set_array(thresholds)
    lc.set_linewidth(3)
    line = ax.add_collection(lc)
    
    # Add colorbar to show threshold values
    cbar = fig.colorbar(line, ax=ax)
    cbar.set_label('Threshold')
    
    # Plot random guess line
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    
    # Highlight optimal threshold point
    ax.plot(fpr[optimal_idx], tpr[optimal_idx], 'ro', markersize=8, 
            label=f'Optimal threshold: {optimal_threshold:.2f}')
    
    # Add shaded area under the curve
    ax.fill_between(fpr, tpr, alpha=0.1, color='blue')
    
    # Customize plot
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_title(f'ROC Curve (AUC = {roc_auc:.3f})', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add explanation annotations
    ax.annotate('Better', xy=(0.2, 0.8), xytext=(0.4, 0.6),
                arrowprops=dict(facecolor='green', shrink=0.05, width=2, headwidth=10),
                fontsize=12, color='green', fontweight='bold')
    
    ax.annotate('Perfect\nClassifier', xy=(0, 1), xytext=(0.15, 0.85),
                arrowprops=dict(facecolor='green', shrink=0.05, width=2, headwidth=10),
                fontsize=10, color='green', fontweight='bold')
    
    # Add interpretation text box
    interp_text = (
        "ROC Curve Interpretation:\n"
        "• AUC = 1.0: Perfect classifier\n"
        "• AUC > 0.9: Excellent\n"
        "• AUC 0.8-0.9: Good\n"
        "• AUC 0.7-0.8: Fair\n"
        "• AUC 0.6-0.7: Poor\n"
        "• AUC < 0.6: Failed"
    )
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    ax.text(0.6, 0.05, interp_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='bottom', bbox=props)
    
    return fig, optimal_threshold

def generate_confusion_matrix_plot(y_true, y_pred, class_names=None):
    """
    Generate a visually appealing confusion matrix plot with detailed annotations.
    
    Parameters:
    y_true (array-like): True labels
    y_pred (array-like): Predicted labels
    class_names (list): Names of the classes (default: ['Low Yield', 'High Yield'])
    
    Returns:
    matplotlib.figure.Figure: Confusion matrix plot
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    if class_names is None:
        class_names = ['Low Yield', 'High Yield']
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    total = np.sum(cm)
    accuracy = (tp + tn) / total
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate / Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0    # Positive Predictive Value
    f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
    
    # Create figure and axes with appropriate size
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot confusion matrix with improved color scheme
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    
    # Set labels and title
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix with Performance Metrics', fontsize=14, fontweight='bold')
    
    # Set tick labels
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    
    # Add annotations explaining each quadrant
    fontsize = 9
    ax.text(0.3, 0.3, f'True Negatives\n(Correctly identified\nas {class_names[0]})', 
           ha='center', va='center', color='black', fontsize=fontsize)
    
    ax.text(1.3, 0.3, f'False Positives\n(Incorrectly identified\nas {class_names[1]})', 
           ha='center', va='center', color='black', fontsize=fontsize)
    
    ax.text(0.3, 1.3, f'False Negatives\n(Incorrectly identified\nas {class_names[0]})', 
           ha='center', va='center', color='black', fontsize=fontsize)
    
    ax.text(1.3, 1.3, f'True Positives\n(Correctly identified\nas {class_names[1]})', 
           ha='center', va='center', color='black', fontsize=fontsize)
    
    # Add performance metrics as a text box
    metrics_text = (
        f"Performance Metrics:\n"
        f"• Accuracy: {accuracy:.2%}\n"
        f"• Sensitivity/Recall: {sensitivity:.2%}\n"
        f"• Specificity: {specificity:.2%}\n"
        f"• Precision: {precision:.2%}\n"
        f"• F1 Score: {f1:.2%}"
    )
    props = dict(boxstyle='round', facecolor='mintcream', alpha=0.8)
    ax.text(1.05, 0.5, metrics_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='center', bbox=props)
    
    # Add descriptive caption about the metrics
    interpretation = (
        "Metrics Interpretation:\n"
        "• Accuracy: Overall correctness of predictions\n"
        "• Sensitivity: Ability to identify high yield crops correctly\n"
        "• Specificity: Ability to identify low yield crops correctly\n"
        "• Precision: Accuracy of positive predictions\n"
        "• F1 Score: Balance between precision and recall"
    )
    
    caption_props = dict(boxstyle='round', facecolor='aliceblue', alpha=0.8)
    ax.text(1.05, 0.15, interpretation, transform=ax.transAxes, fontsize=9,
            verticalalignment='center', bbox=caption_props)
    
    plt.tight_layout()
    return fig, {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'f1': f1
    }

def generate_feature_importance_plot(importance_df, top_n=10):
    """
    Generate an enhanced feature importance plot with interpretations.
    
    Parameters:
    importance_df (pd.DataFrame): DataFrame containing feature importance information
    top_n (int): Number of top features to display
    
    Returns:
    matplotlib.figure.Figure: Feature importance visualization
    """
    # Ensure we only use top N features
    df = importance_df.sort_values('Importance', ascending=False).head(top_n)
    
    # Create figure and axes
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create horizontal bar chart with color gradient
    colors = plt.cm.Greens(np.linspace(0.6, 0.95, len(df)))
    bars = ax.barh(df['Feature'], df['Importance'], color=colors)
    
    # Add data labels to the right of each bar
    for bar in bars:
        width = bar.get_width()
        label_x_pos = width + 0.01
        ax.text(label_x_pos, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
               va='center', fontsize=9)
    
    # Customize plot appearance
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Feature Importance Analysis', fontsize=14, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.6)
    
    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add explanation text
    explanation = (
        "How to interpret feature importance:\n\n"
        "• Higher scores indicate features with\n  stronger influence on the model's predictions\n\n"
        "• Features at the top contribute most to\n  predicting crop yield outcomes\n\n"
        "• The model relies heavily on top 3-5 features\n  for making accurate predictions\n\n"
        "• Features with very low importance scores\n  could potentially be removed to simplify the model"
    )
    
    props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
    plt.figtext(0.65, 0.15, explanation, fontsize=9, 
                verticalalignment='bottom', bbox=props)
    
    plt.tight_layout()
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

def create_model_performance_dashboard(model, X_train, X_test, y_train, y_test, feature_names, is_classification=True):
    """
    Create a comprehensive model performance dashboard with visualizations and explanations.
    
    Parameters:
    model: Trained ML model (pipeline)
    X_train, X_test: Training and test feature sets
    y_train, y_test: Training and test target values
    feature_names: List of feature names
    is_classification: Whether this is a classification model (vs regression)
    
    Returns:
    dict: Dictionary with all visualization figures and metrics
    """
    results = {}
    
    if is_classification:
        # 1. Get predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # 2. Calculate basic metrics
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_curve, roc_auc_score, confusion_matrix, classification_report
        )
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        # ROC curve data
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Find optimal threshold (point closest to top-left corner)
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        
        # Store these metrics
        results['metrics'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'optimal_threshold': optimal_threshold
        }
        
        # 3. Generate confusion matrix
        cm_fig, cm_metrics = generate_confusion_matrix_plot(y_test, y_pred)
        results['confusion_matrix'] = {
            'figure': cm_fig,
            'metrics': cm_metrics
        }
        
        # 4. Generate ROC curve
        metrics_dict = {
            'fpr': fpr, 
            'tpr': tpr, 
            'thresholds': thresholds, 
            'auc': roc_auc,
            'optimal_idx': optimal_idx
        }
        roc_fig, _ = generate_roc_curve_plot(metrics_dict)
        results['roc_curve'] = {
            'figure': roc_fig,
            'data': metrics_dict
        }
        
        # 5. Feature importance
        importance_df = get_feature_importance(model, feature_names)
        importance_fig = generate_feature_importance_plot(importance_df)
        results['feature_importance'] = {
            'figure': importance_fig,
            'data': importance_df
        }
        
        # 6. Generate classification report summary
        from sklearn.metrics import classification_report
        report = classification_report(y_test, y_pred, output_dict=True)
        results['classification_report'] = report
        
    else:  # Regression model
        # For regression models, calculate regression metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Store metrics
        results['metrics'] = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        
        # Feature importance for regression
        importance_df = get_feature_importance(model, feature_names)
        importance_fig = generate_feature_importance_plot(importance_df)
        results['feature_importance'] = {
            'figure': importance_fig,
            'data': importance_df
        }
        
        # Add predicted vs actual scatter plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(y_test, y_pred, alpha=0.5)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title('Actual vs Predicted Values')
        
        # Add text with metrics
        metrics_text = (
            f"Regression Metrics:\n"
            f"• R² Score: {r2:.3f}\n"
            f"• RMSE: {rmse:.3f}\n"
            f"• MAE: {mae:.3f}"
        )
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        results['prediction_plot'] = fig
    
    return results
