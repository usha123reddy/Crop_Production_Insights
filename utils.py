import pandas as pd
import numpy as np
import streamlit as st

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
