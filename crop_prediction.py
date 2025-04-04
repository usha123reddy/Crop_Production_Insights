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
    # Remove the header since it's handled by the radio button style in main app
    
    # Create a cleaner design with two sections
    prediction_tab = st.radio(
        "Select Prediction Type",
        ["Crop Recommendation System", "Yield Classification"], 
        horizontal=True,
        label_visibility="collapsed"
    )
    
    if prediction_tab == "Yield Classification":
        st.subheader("Crop Yield Classification with Random Forest")
        
        # Layout matching the design of the screenshot 
        left_col, right_col = st.columns([2, 1])
        
        with left_col:
            st.markdown("""
            This model classifies agricultural regions based on their yield potential.
            It uses historical data to identify patterns in high-yielding vs. low-yielding areas.
            """)
        
        # Model configuration - simplified to a small sidebar
        with st.expander("🛠️ Model Configuration", expanded=False):
            # Option to set threshold manually
            use_median = st.checkbox("Use median as threshold", value=True)
            
            if use_median:
                threshold = None
                st.write("Using median yield as classification threshold")
            else:
                threshold = st.slider(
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
            # Display metrics in a more visual way
            st.subheader("Model Performance")
            
            # Create a nicer metrics display
            metrics_cols = st.columns(3)
            
            # Accuracy metric with better styling
            metrics_cols[0].markdown(
                f"""
                <div style="background-color: #f8f9fa; padding: 10px; border-radius: 5px; text-align: center; border: 1px solid #dee2e6;">
                    <div style="font-size: 24px; font-weight: bold; color: #28a745;">{accuracy:.2%}</div>
                    <div style="font-size: 14px; color: #6c757d;">Accuracy</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # AUC metric
            metrics_cols[1].markdown(
                f"""
                <div style="background-color: #f8f9fa; padding: 10px; border-radius: 5px; text-align: center; border: 1px solid #dee2e6;">
                    <div style="font-size: 24px; font-weight: bold; color: #007bff;">{roc_auc:.2f}</div>
                    <div style="font-size: 14px; color: #6c757d;">AUC</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Threshold metric
            metrics_cols[2].markdown(
                f"""
                <div style="background-color: #f8f9fa; padding: 10px; border-radius: 5px; text-align: center; border: 1px solid #dee2e6;">
                    <div style="font-size: 24px; font-weight: bold; color: #6f42c1;">{used_threshold:.2f}</div>
                    <div style="font-size: 14px; color: #6c757d;">Threshold</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Create a two-column layout for ROC curve and feature importance
            col1, col2 = st.columns(2)
            
            with col1:
                # Display ROC curve with better styling
                st.subheader("ROC Curve")
                st.pyplot(roc_fig)
            
            with col2:
                # Display feature importance with better styling
                st.subheader("Feature Importance")
                
                # Create a horizontal bar chart for feature importance
                fig, ax = plt.subplots(figsize=(8, 5))
                bars = ax.barh(
                    feature_importance['Feature'][::-1], 
                    feature_importance['Importance'][::-1],
                    color='#4CAF50'
                )
                ax.set_xlabel('Importance Score')
                ax.set_title('Feature Importance')
                
                # Add percentage labels to the bars
                for bar in bars:
                    width = bar.get_width()
                    label_x_pos = width + 0.01
                    ax.text(label_x_pos, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
                           va='center')
                
                # Remove top and right spines
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                # Add grid lines for readability
                ax.grid(axis='x', linestyle='--', alpha=0.6)
                
                st.pyplot(fig)
            
            # Yield Prediction Explorer section
            st.subheader("Yield Prediction Explorer")
            st.markdown("Select a region to explore crop yield predictions")
            
            # State and district selector in two columns
            sel_col1, sel_col2 = st.columns(2)
            
            with sel_col1:
                pred_state = st.selectbox(
                    "Select State",
                    options=sorted(df['State'].unique().tolist())
                )
            
            with sel_col2:
                if pred_state:
                    available_districts = sorted(df[df['State'] == pred_state]['District'].unique())
                    if available_districts:
                        pred_district = st.selectbox(
                            "Select District",
                            options=available_districts
                        )
                    else:
                        pred_district = None
                        st.warning("No districts available for this state")
                else:
                    pred_district = None
                    st.info("Please select a state first")
            
            if pred_state and pred_district:
                # Get recommendations
                recommendations = predict_best_crops(df, pred_state, pred_district)
                
                if recommendations:
                    st.subheader(f"Yield Predictions for {pred_district}, {pred_state}")
                    
                    # Create a container for the predictions
                    pred_container = st.container()
                    
                    with pred_container:
                        # Show top 3 recommendations in a modern card design
                        for i, (crop, yield_val, probability) in enumerate(recommendations[:3]):
                            card_bg_color = "#f8f9fa" if i % 2 == 0 else "#ffffff"
                            text_color = "#212529"
                            
                            # Determine color based on probability
                            if probability > 80:
                                progress_color = "#28a745"  # Green for high probability
                            elif probability > 50:
                                progress_color = "#ffc107"  # Yellow for medium
                            else:
                                progress_color = "#dc3545"  # Red for low
                            
                            pred_container.markdown(
                                f"""
                                <div style="background-color: {card_bg_color}; border-radius: 5px; padding: 15px; margin-bottom: 15px; border: 1px solid #dee2e6;">
                                    <div style="display: flex; justify-content: space-between; align-items: center;">
                                        <h4 style="margin: 0; color: {text_color};">{crop}</h4>
                                        <span style="font-weight: bold; color: {text_color};">Yield: {yield_val:.2f} t/ha</span>
                                    </div>
                                    <div style="margin-top: 10px;">
                                        <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                                            <span style="font-size: 14px; color: #6c757d;">Success Probability</span>
                                            <span style="font-size: 14px; color: {text_color};">{probability:.1f}%</span>
                                        </div>
                                        <div style="width: 100%; height: 8px; background-color: #e9ecef; border-radius: 4px; overflow: hidden;">
                                            <div style="width: {probability}%; height: 100%; background-color: {progress_color};"></div>
                                        </div>
                                    </div>
                                </div>
                                """, 
                                unsafe_allow_html=True
                            )
                else:
                    st.info("No crop yield predictions available for the selected region.")
    
    elif prediction_tab == "Crop Recommendation System":
        st.subheader("Crop Recommendation System")
        
        # Create a layout matching the screenshot
        col1, col2 = st.columns(2)
        with col1:
            state = st.selectbox("Select State", sorted(df['State'].unique().tolist()))
            
        with col2:
            # Set a default district if available
            if state:
                districts = sorted(df[df['State'] == state]['District'].unique())
                if len(districts) > 0:
                    district = st.selectbox("Select District", districts)
                else:
                    district = None
                    st.error("No districts available for the selected state.")
            else:
                district = None
                st.info("Please select a state first.")
        
        if state and district:
            st.subheader(f"Top Recommended Crops for {district}, {state}")
            
            # Get crop recommendations based on the data
            recommendations = predict_best_crops(df, state, district)
            
            if recommendations:
                for i, (crop, yield_val, probability) in enumerate(recommendations[:3]):  # Limit to top 3 recommendations
                    # Format the recommendation cards to match the screenshot
                    # Create a card with left border accent and clean design
                    card_bg_color = "#f0f7ff" if i % 2 == 0 else "#f9f9f9"
                    border_color = "#4CAF50"  # Green accent color
                    
                    # Calculate progress bar style
                    progress_color = "#4CAF50"
                    
                    st.markdown(
                        f"""
                        <div style="background-color: {card_bg_color}; border-radius: 5px; padding: 15px; margin-bottom: 15px; border-left: 5px solid {border_color};">
                            <h3 style="margin-top: 0; font-size: 18px;">#{i+1}: {crop}</h3>
                            <div style="margin-bottom: 5px;">
                                <span style="font-size: 14px;">Average Yield: {yield_val:.2f} tonnes/hectare</span>
                            </div>
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px;">
                                <span style="font-size: 14px;">Success Probability: {probability:.1f}%</span>
                            </div>
                            <div style="width: 100%; height: 8px; background-color: #e0e0e0; border-radius: 4px;">
                                <div style="width: {probability}%; height: 100%; background-color: {progress_color}; border-radius: 4px;"></div>
                            </div>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                
                # Add the Detailed Crop Analysis section
                st.subheader("Detailed Crop Analysis")
                st.markdown("Select a crop to see detailed production history")
                
                # Default to the first recommended crop
                default_crop = recommendations[0][0] if recommendations else ""
                selected_crop = st.selectbox("", [rec[0] for rec in recommendations], index=0, label_visibility="collapsed")
                
                if selected_crop:
                    # Create a detailed analysis section
                    st.markdown(f"<h2>Production History for {selected_crop}</h2>", unsafe_allow_html=True)
                    
                    # Show production trend analysis with bullet points
                    st.markdown("### Production Trend Analysis:")
                    
                    # Generate some trend analysis (this would be dynamic in a real application)
                    history_df = get_crop_production_history(df, state, district, selected_crop)
                    
                    if not history_df.empty:
                        # Calculate some statistics for display
                        years_span = len(history_df['Year'].unique())
                        avg_production = history_df['Total_Production'].mean()
                        
                        # Calculate trend (simple linear regression)
                        if len(history_df) > 1:
                            years_numeric = np.arange(len(history_df))
                            trend_coef = np.polyfit(years_numeric, history_df['Total_Production'], 1)[0]
                            percent_change = (trend_coef / history_df['Total_Production'].iloc[0]) * 100 if history_df['Total_Production'].iloc[0] != 0 else 0
                            
                            trend_direction = "increasing" if percent_change > 0 else "decreasing"
                            trend_text = f"{abs(percent_change):.1f}%"
                        else:
                            trend_direction = "stable"
                            trend_text = "0.0%"
                        
                        # Display bullet points
                        st.markdown(f"""
                        * Historical data spans {years_span} years
                        * Production is slightly {trend_direction} ({trend_text})
                        * Average annual production: {avg_production:.2f} tonnes
                        """)
                        
                        # Create the chart
                        st.markdown(f"### {selected_crop} Production in {district}, {state}")
                        
                        # Create a line chart for production history
                        fig = plt.figure(figsize=(10, 6))
                        
                        if len(history_df) > 0:
                            # Sort by year to ensure proper line plot
                            history_df = history_df.sort_values('Year')
                            
                            # Create the chart with proper styling to match screenshot
                            plt.plot(
                                history_df['Year'], 
                                history_df['Total_Production'], 
                                marker='o', 
                                linestyle='-', 
                                color='#1f77b4',  # Blue color matching screenshot
                                linewidth=2
                            )
                            
                            # Set range with some buffer
                            ymin = max(0, history_df['Total_Production'].min() * 0.9)
                            ymax = history_df['Total_Production'].max() * 1.1
                            
                            # Set y-axis limit to match screenshot style
                            plt.ylim(ymin, ymax)
                            
                            # Add horizontal grid lines only
                            plt.grid(axis='y', linestyle='--', alpha=0.7)
                            
                            # Format the y-axis with K/M suffix
                            plt.ticklabel_format(style='plain', axis='y')
                            
                            # Label the axes
                            plt.xlabel('Year')
                            plt.ylabel('Production (Tonnes)')
                            
                            # Remove the top and right spines to match the screenshot
                            plt.gca().spines['top'].set_visible(False)
                            plt.gca().spines['right'].set_visible(False)
                            
                            # Display the matplotlib figure in Streamlit
                            st.pyplot(fig)
                        else:
                            st.info("Not enough historical data available for this crop.")
                    else:
                        st.info("No historical production data available for this crop in this region.")
            else:
                st.info("No crop recommendations available for this region. Try a different location.")