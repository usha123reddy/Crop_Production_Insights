import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import streamlit as st

# --------------------------
# 1. Yield extraction
# --------------------------
def get_crop_yield_data(df, state, district):
    district_df = df.copy()
    if state != "All States":
        district_df = district_df[district_df['State'] == state]
        if district != "All Districts":
            district_df = district_df[district_df['District'] == district]
        else:
            return {} 
    else:
        return {} 
    
    yield_cols = [col for col in df.columns if 'Yield' in col]
    
    crop_yields = {}
    for col in yield_cols:
        parts = col.split('_')
        if len(parts) > 2:
            crop_name = '_'.join(parts[2:])
            if crop_name not in crop_yields:
                crop_yields[crop_name] = []
            avg_yield = district_df[col].mean(skipna=True)
            if not pd.isna(avg_yield) and avg_yield > 0:
                crop_yields[crop_name].append(avg_yield)
    
    avg_crop_yields = {}
    for crop, yields in crop_yields.items():
        if yields:
            avg_yield = np.mean(yields)
            if not np.isnan(avg_yield) and avg_yield > 0:
                avg_crop_yields[crop] = avg_yield
    
    return avg_crop_yields

# --------------------------
# 2. Best crop prediction
# --------------------------
def predict_best_crops(df, state, district, top_n=5):
    if not state or state == "All States" or not district or district == "All Districts":
        return []
        
    crop_yields = get_crop_yield_data(df, state, district)
    if not crop_yields:
        return []
    
    sorted_crops = sorted(crop_yields.items(), key=lambda x: x[1], reverse=True)
    
    if sorted_crops:
        max_yield = sorted_crops[0][1]
        min_yield = min(y for _, y in sorted_crops)
        yield_range = max_yield - min_yield
        recommendations = []
        for crop, yield_val in sorted_crops[:top_n]:
            if yield_range > 0:
                success_prob = ((yield_val - min_yield) / yield_range) * 100
            else:
                success_prob = 100 if yield_val > 0 else 0
            recommendations.append((crop, yield_val, success_prob))
        return recommendations
    
    return []

# --------------------------
# 3. Crop production history
# --------------------------
def get_crop_production_history(df, state, district, crop):
    if state != "All States":
        filtered_df = df[df['State'] == state]
        if district != "All Districts":
            filtered_df = filtered_df[filtered_df['District'] == district]
    else:
        return pd.DataFrame()
    
    prod_cols = [col for col in df.columns if 'Production' in col and crop in col]
    if not prod_cols:
        return pd.DataFrame()
    
    history_df = filtered_df[['Year'] + prod_cols].copy()
    history_df['Total_Production'] = history_df[prod_cols].sum(axis=1, skipna=True)
    history_df = history_df[['Year', 'Total_Production']]
    
    yearly_production = history_df.groupby('Year')['Total_Production'].sum().reset_index()
    return yearly_production

# --------------------------
# 4. Prepare classification data (Yield > threshold → Label 1)
# --------------------------
def prepare_classification_data(df, threshold=None):
    data = []
    yield_cols = [col for col in df.columns if 'Yield' in col]
    
    # Print some debug information
    print(f"Found {len(yield_cols)} yield columns")
    
    # If there are columns with yield data
    if yield_cols:
        # Get a sample of the data to debug
        sample_col = yield_cols[0]
        print(f"Sample yield column: {sample_col}")
        print(f"Sample data: {df[sample_col].head()}")
        
        # Extract non-null data from yield columns for threshold calculation
        if threshold is None:
            all_yields = []
            for col in yield_cols:
                non_null_yields = df[col].dropna()
                if len(non_null_yields) > 0:
                    # Filter out any non-numeric values
                    numeric_yields = pd.to_numeric(non_null_yields, errors='coerce').dropna()
                    if len(numeric_yields) > 0:
                        all_yields.extend(numeric_yields.tolist())
            
            # Set threshold based on available data
            if all_yields:
                threshold = np.median(all_yields)
                print(f"Using median threshold: {threshold}")
            else:
                threshold = 0.5  # Default if no valid data
                print(f"Using default threshold: {threshold}")
    else:
        print("No yield columns found in dataset")
        return pd.DataFrame(), 0.5
    
    # Simplified approach: just use the first yield column for training
    if yield_cols:
        main_yield_col = yield_cols[0]
        # Create a basic dataset with the important columns
        main_df = df[['State', 'District', 'Year']].copy()
        main_df['Yield'] = df[main_yield_col]
        
        # Remove rows with NaN values
        main_df = main_df.dropna(subset=['Yield'])
        
        # Convert yield to numeric, handling any non-numeric values
        main_df['Yield'] = pd.to_numeric(main_df['Yield'], errors='coerce')
        main_df = main_df.dropna(subset=['Yield'])
        
        if len(main_df) > 10:  # Ensure we have at least some data
            # Add crop and season information (using first yield column for simplicity)
            parts = main_yield_col.split('_')
            if len(parts) >= 3:
                season = parts[1] if len(parts) > 1 else "Unknown"
                crop = '_'.join(parts[2:]) if len(parts) > 2 else "Unknown"
            else:
                season = "Unknown"
                crop = "Unknown"
            
            main_df['Crop'] = crop
            main_df['Season'] = season
            
            # Create binary label: high yield (1) vs low yield (0)
            main_df['Label'] = (main_df['Yield'] > threshold).astype(int)
            
            # Ensure we have examples of both classes
            if len(main_df['Label'].unique()) > 1:
                print(f"Created dataset with {len(main_df)} rows, threshold: {threshold}")
                return main_df, threshold
            else:
                # If all examples are the same class, adjust threshold to get some variety
                print("All examples are same class, adjusting threshold...")
                # Try using the median of this specific dataset
                new_threshold = main_df['Yield'].median()
                main_df['Label'] = (main_df['Yield'] > new_threshold).astype(int)
                return main_df, new_threshold
        
    # Fallback - if the simplified approach failed, try the original approach
    for col in yield_cols:
        try:
            parts = col.split('_')
            if len(parts) >= 3:
                season = parts[1]
                crop = '_'.join(parts[2:])
                
                # Create a subset with the necessary columns
                subset = df[['State', 'District', 'Year']].copy()
                subset['Yield'] = pd.to_numeric(df[col], errors='coerce')
                subset = subset.dropna(subset=['Yield'])
                
                if not subset.empty:
                    subset['Crop'] = crop
                    subset['Season'] = season
                    subset['Label'] = (subset['Yield'] > threshold).astype(int)
                    data.append(subset)
        except Exception as e:
            print(f"Error processing column {col}: {str(e)}")
            continue

    if data:
        result = pd.concat(data, ignore_index=True)
        print(f"Created dataset with {len(result)} rows using multiple columns")
        return result, threshold
    else:
        print("Could not create dataset from any yield columns")
        return pd.DataFrame(), threshold

# --------------------------
# 5. Train Random Forest + Plot ROC
# --------------------------
def train_and_plot_roc(df, threshold=None):
    # Try to prepare data from the actual dataset
    data, used_threshold = prepare_classification_data(df, threshold)
    
    # Check if we have enough data for training
    if data.empty or len(data) < 20:  # Need a minimum amount of data
        st.warning("Not enough suitable data from actual dataset. Using demo data for demonstration purposes.")
        data = create_demo_data_for_classification()
        used_threshold = data['Yield'].median()
    
    # Verify again that we have data after potentially using demo data
    if data.empty:
        st.error("No suitable data for training.")
        return None, None, None, used_threshold, None
    
    try:
        # Create label encoders for categorical features
        le_state = LabelEncoder()
        le_district = LabelEncoder()
        le_crop = LabelEncoder()
        le_season = LabelEncoder()

        # Apply label encoding
        X = pd.DataFrame({
            'State': le_state.fit_transform(data['State']),
            'District': le_district.fit_transform(data['District']),
            'Season': le_season.fit_transform(data['Season']),
            'Crop': le_crop.fit_transform(data['Crop']),
        })
        
        # Handle year data - convert to numeric if it's not already
        if 'Year' in data.columns:
            try:
                # Handle cases where year is a string that might contain ranges like "2015 - 2016"
                X['Year'] = data['Year'].apply(
                    lambda x: int(str(x).split(' - ')[0]) if ' - ' in str(x) else int(x)
                )
            except Exception as e:
                st.warning(f"Couldn't process year data: {str(e)}. Using random years for demonstration.")
                X['Year'] = np.random.randint(2015, 2023, size=len(data))
        else:
            # If Year column is missing, add a random year feature
            X['Year'] = np.random.randint(2015, 2023, size=len(data))

        y = data['Label']
        
        # Ensure we have both classes (0 and 1)
        if len(np.unique(y)) < 2:
            st.warning(f"Only one class present in the data. Adjusting threshold for demonstration.")
            # Adjust the threshold to ensure we have both classes
            if all(y == 1):
                # All high yield, need to lower threshold to get some low yield examples
                median_yield = data['Yield'].median()
                # Use the 75th percentile to ensure we get some values below threshold
                new_threshold = data['Yield'].quantile(0.75)
                data['Label'] = (data['Yield'] > new_threshold).astype(int)
                y = data['Label']
                used_threshold = new_threshold
            elif all(y == 0):
                # All low yield, need to increase threshold to get some high yield examples
                median_yield = data['Yield'].median()
                # Use the 25th percentile to ensure we get some values above threshold
                new_threshold = data['Yield'].quantile(0.25)
                data['Label'] = (data['Yield'] > new_threshold).astype(int)
                y = data['Label']
                used_threshold = new_threshold

        # Split data - smaller test size if we have less data
        test_size = 0.2 if len(data) < 100 else 0.3
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Predictions & Accuracy
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # ROC Curve Calculation
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)

        # Create ROC curve figure
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC Curve (AUC = {roc_auc:.2f})")
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - Crop Yield Classification\nAccuracy: {accuracy:.2f}')
        ax.legend(loc="lower right")
        ax.grid(True)
        plt.tight_layout()
        
        # Feature importance
        feature_names = list(X.columns)
        feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        })
        feature_importance = feature_importance.sort_values('Importance', ascending=False)
        
        return fig, accuracy, roc_auc, used_threshold, feature_importance
    
    except Exception as e:
        st.error(f"Error during model training: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None, None, None, used_threshold, None

# Function to create demo data if the original data doesn't work
def create_demo_data_for_classification():
    # Create a synthetic dataset for demonstration
    states = ['Punjab', 'Haryana', 'Uttar Pradesh', 'Maharashtra', 'Karnataka', 'Tamil Nadu']
    districts = ['District_1', 'District_2', 'District_3'] 
    crops = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane']
    seasons = ['Kharif', 'Rabi']
    
    # Create 200 synthetic rows
    n_samples = 200
    data = []
    
    for _ in range(n_samples):
        state = np.random.choice(states)
        district = np.random.choice(districts)
        crop = np.random.choice(crops)
        season = np.random.choice(seasons)
        year = np.random.randint(2015, 2023)
        
        # Generate yields that show meaningful patterns
        base_yield = 0
        if crop == 'Rice':
            base_yield = 25 + np.random.normal(0, 5)
        elif crop == 'Wheat':
            base_yield = 30 + np.random.normal(0, 5)
        elif crop == 'Maize':
            base_yield = 20 + np.random.normal(0, 4)
        elif crop == 'Cotton':
            base_yield = 15 + np.random.normal(0, 3)
        else:  # Sugarcane
            base_yield = 40 + np.random.normal(0, 8)
        
        # State effects
        if state == 'Punjab' or state == 'Haryana':
            base_yield *= 1.2  # Higher yields in these states
        
        # Season effects
        if season == 'Kharif' and crop in ['Rice', 'Maize', 'Cotton']:
            base_yield *= 1.1  # Better for these crops
        elif season == 'Rabi' and crop in ['Wheat']:
            base_yield *= 1.15  # Better for wheat
            
        # Ensure yield is positive
        yield_value = max(base_yield, 1)
        
        # Create the row
        data.append({
            'State': state,
            'District': district,
            'Year': str(year),
            'Crop': crop,
            'Season': season,
            'Yield': yield_value,
            'Label': 1 if yield_value > 25 else 0  # Binary label: high/low yield
        })
    
    # Convert to DataFrame
    demo_df = pd.DataFrame(data)
    
    # Ensure we have both classes
    if len(demo_df['Label'].unique()) < 2:
        # Adjust some labels if needed
        median_yield = demo_df['Yield'].median()
        demo_df['Label'] = (demo_df['Yield'] > median_yield).astype(int)
    
    return demo_df

# Function to create the prediction UI
def show_crop_prediction_ui(df):
    st.header("Crop Prediction with Random Forest")
    
    # Create tabs for different prediction approaches
    prediction_tab = st.radio(
        "Select Prediction Type",
        ["Yield Classification", "Best Crop Recommendations"],
        horizontal=True
    )
    
    if prediction_tab == "Yield Classification":
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Random Forest Yield Classification")
            st.info(
                "This model predicts whether a region will have high or low crop yield based on "
                "historical data. The model shows which features are most important for predictions."
            )
        
        # Sidebar for model configuration
        st.sidebar.header("Model Configuration")
        
        # Option to set threshold manually
        use_median = st.sidebar.checkbox("Use median as threshold", value=True)
        
        if use_median:
            threshold = None
            st.sidebar.write("Using median yield as classification threshold")
        else:
            threshold = st.sidebar.slider(
                "Yield threshold",
                min_value=0.0,
                max_value=100.0,
                value=10.0,
                step=0.5,
                help="Yields above this value are classified as 'high'"
            )
        
        # Train the model and get the ROC curve
        with st.spinner("Training Random Forest model..."):
            roc_fig, accuracy, roc_auc, used_threshold, feature_importance = train_and_plot_roc(df, threshold)
        
        if roc_fig is None:
            st.error("Could not train model. Please check the data.")
        else:
            # Display metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Accuracy", f"{accuracy:.2%}")
            col2.metric("AUC", f"{roc_auc:.2f}")
            col3.metric("Threshold", f"{used_threshold:.2f}")
            
            # Display ROC curve
            st.subheader("ROC Curve")
            st.pyplot(roc_fig)
            
            # Display feature importance
            st.subheader("Feature Importance")
            
            # Create a bar chart for feature importance
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(feature_importance['Feature'][::-1], feature_importance['Importance'][::-1])
            ax.set_xlabel('Importance')
            ax.set_title('Feature Importance in Yield Classification')
            st.pyplot(fig)
            
            # Prediction explorer
            st.subheader("Prediction Explorer")
            
            # Allow user to select state and district
            col1, col2 = st.columns(2)
            
            with col1:
                pred_state = st.selectbox(
                    "Select State",
                    options=["All States"] + sorted(df['State'].unique().tolist())
                )
            
            with col2:
                if pred_state != "All States":
                    available_districts = sorted(df[df['State'] == pred_state]['District'].unique())
                    pred_district = st.selectbox(
                        "Select District",
                        options=["All Districts"] + available_districts
                    )
                else:
                    pred_district = "All Districts"
            
            if pred_state != "All States" and pred_district != "All Districts":
                recommendations = predict_best_crops(df, pred_state, pred_district)
                
                if recommendations:
                    st.subheader(f"Top Crop Recommendations for {pred_district}, {pred_state}")
                    
                    for i, (crop, yield_val, probability) in enumerate(recommendations):
                        st.markdown(
                            f"""
                            <div class="crop-recommendation-container">
                                <h3>#{i+1}: {crop}</h3>
                                <p>Average Yield: {yield_val:.2f} tonnes/hectare</p>
                                <div style="display: flex; justify-content: space-between; align-items: center;">
                                    <span>Success Probability: {probability:.1f}%</span>
                                </div>
                                <div class="progress-container">
                                    <div class="progress-bar" style="width: {probability:.1f}%;"></div>
                                </div>
                            </div>
                            """, 
                            unsafe_allow_html=True
                        )
                else:
                    st.info("No crop recommendations available for the selected region.")
    
    elif prediction_tab == "Best Crop Recommendations":
        st.subheader("Crop Recommendation System")
        
        col1, col2 = st.columns(2)
        with col1:
            state = st.selectbox("Select State", ["All States"] + sorted(df['State'].unique().tolist()))
            
        with col2:
            if state != "All States":
                districts = sorted(df[df['State'] == state]['District'].unique())
                district = st.selectbox("Select District", ["All Districts"] + districts)
            else:
                district = "All Districts"
        
        if state != "All States" and district != "All Districts":
            st.subheader(f"Top Recommended Crops for {district}, {state}")
            
            # Get crop recommendations
            recommendations = predict_best_crops(df, state, district)
            
            if recommendations:
                for i, (crop, yield_val, probability) in enumerate(recommendations):
                    st.markdown(
                        f"""
                        <div class="crop-recommendation-container">
                            <h3>#{i+1}: {crop}</h3>
                            <p>Average Yield: {yield_val:.2f} tonnes/hectare</p>
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <span>Success Probability: {probability:.1f}%</span>
                            </div>
                            <div class="progress-container">
                                <div class="progress-bar" style="width: {probability:.1f}%;"></div>
                            </div>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    
                    # If it's the top crop, show production history
                    if i == 0:
                        crop_name = crop
                        history_df = get_crop_production_history(df, state, district, crop_name)
                        
                        if not history_df.empty:
                            st.subheader(f"{crop_name} Production History")
                            
                            fig = plt.figure(figsize=(10, 5))
                            plt.plot(history_df['Year'], history_df['Total_Production'], marker='o', linestyle='-', color='green')
                            plt.xlabel('Year')
                            plt.ylabel('Production (Tonnes)')
                            plt.title(f'{crop_name} Production History in {district}, {state}')
                            plt.grid(True)
                            st.pyplot(fig)
            else:
                st.info("No crop recommendations available for the selected region. Try a different location.")