import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from utils import load_data, filter_data, get_summary_stats
import base64
from io import BytesIO

# Set page configuration
st.set_page_config(
    page_title="Indian Agricultural Data Dashboard",
    page_icon="🌾",
    layout="wide"
)

# Define the stock photos
stock_photos = {
    "crops": [
        "https://images.unsplash.com/photo-1650192559558-d691bf19568e",
        "https://images.unsplash.com/photo-1671137228100-323d9dab80a2",
        "https://images.unsplash.com/photo-1677887724347-a1c4636e402c",
        "https://images.unsplash.com/photo-1613634436937-c899a7f9bbe5"
    ],
    "landscapes": [
        "https://images.unsplash.com/photo-1735825058944-92079f2ccb01",
        "https://images.unsplash.com/photo-1524115421888-ea696c03989f",
        "https://images.unsplash.com/photo-1739604563235-fa355e050722",
        "https://images.unsplash.com/photo-1736914328955-941677fb4740"
    ],
    "visualizations": [
        "https://images.unsplash.com/photo-1526628953301-3e589a6a8b74",
        "https://images.unsplash.com/photo-1542744173-05336fcc7ad4"
    ]
}

# Title and introduction
st.title("🌾 Indian Agricultural Data Dashboard")

# Create a carousel of images using columns
cols = st.columns(3)
with cols[0]:
    st.image(stock_photos["crops"][0], caption="Indian Crops", use_column_width=True)
with cols[1]:
    st.image(stock_photos["landscapes"][0], caption="Farming Landscape", use_column_width=True)
with cols[2]:
    st.image(stock_photos["visualizations"][0], caption="Agricultural Analytics", use_column_width=True)

st.markdown("""
This dashboard provides comprehensive insights into agricultural production patterns across India.
Analyze crop yields, compare state and district performance, and identify trends over time.
""")

# Data upload section
st.subheader("📊 Data Input")
st.markdown("Upload your agricultural data CSV file or use the default dataset.")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

# Load data based on user input or default
if uploaded_file is not None:
    df = load_data(uploaded_file)
    st.success("Custom data loaded successfully!")
else:
    try:
        df = load_data("attached_assets/crop_production_india.csv")
        st.info("Using default dataset: Indian Crop Production Data")
    except FileNotFoundError:
        st.error("Default dataset not found. Please upload a CSV file.")
        df = None

# Continue only if data is loaded
if df is not None:
    # Show basic dataset information
    st.subheader("Dataset Overview")
    
    # Display metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{df.shape[0]:,}")
    with col2:
        st.metric("Years Covered", f"{df['Year'].nunique()}")
    with col3:
        st.metric("States", f"{df['State'].nunique()}")
    with col4:
        st.metric("Districts", f"{df['District'].nunique()}")

    # Extract crop names from column headers
    crop_columns = [col for col in df.columns if any(x in col for x in ['Area', 'Production', 'Yield'])]
    crop_names = set()
    for col in crop_columns:
        parts = col.split('_')
        if len(parts) >= 3:
            crop_name = '_'.join(parts[2:])
            crop_names.add(crop_name)
    
    st.metric("Crops Tracked", f"{len(crop_names)}")
    
    # Filtering options
    st.subheader("🔍 Filter Data")
    
    # Create tabs for different analysis views
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "State & District Analysis", 
        "Crop Analysis", 
        "Trend Analysis", 
        "Yield Comparison", 
        "Data Table"
    ])
    
    with tab1:
        st.subheader("State and District Production Analysis")
        
        # Filters for state and district analysis
        col1, col2, col3 = st.columns(3)
        with col1:
            selected_states = st.multiselect(
                "Select States", 
                options=sorted(df['State'].unique()),
                default=sorted(df['State'].unique())[0:3]
            )
        
        with col2:
            if selected_states:
                available_districts = sorted(df[df['State'].isin(selected_states)]['District'].unique())
                selected_districts = st.multiselect(
                    "Select Districts", 
                    options=available_districts,
                    default=available_districts[0:3] if len(available_districts) >= 3 else available_districts
                )
            else:
                selected_districts = []
                st.warning("Please select at least one state")
        
        with col3:
            selected_years = st.multiselect(
                "Select Years",
                options=sorted(df['Year'].unique()),
                default=sorted(df['Year'].unique())[-5:] if len(df['Year'].unique()) >= 5 else sorted(df['Year'].unique())
            )
        
        # Filter data based on selections
        filtered_df = filter_data(df, selected_states, selected_districts, selected_years)
        
        if filtered_df.empty:
            st.warning("No data available for the selected filters. Please adjust your selection.")
        else:
            # State comparison chart
            st.subheader("State-wise Agricultural Production")
            
            # Get production columns
            production_cols = [col for col in filtered_df.columns if 'Production' in col]
            
            # Aggregate production data by state
            state_production = filtered_df.groupby('State')[production_cols].sum().reset_index()
            state_production['Total Production'] = state_production[production_cols].sum(axis=1)
            
            # Create bar chart
            fig = px.bar(
                state_production.sort_values('Total Production', ascending=False), 
                x='State', 
                y='Total Production',
                title="Total Agricultural Production by State",
                color='State',
                labels={'Total Production': 'Total Production (Tonnes)', 'State': 'State'},
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # District comparison within selected states
            if selected_districts:
                st.subheader("District-wise Agricultural Production")
                
                # Aggregate production data by district
                district_production = filtered_df.groupby(['State', 'District'])[production_cols].sum().reset_index()
                district_production['Total Production'] = district_production[production_cols].sum(axis=1)
                
                # Create bar chart
                fig = px.bar(
                    district_production.sort_values('Total Production', ascending=False), 
                    x='District', 
                    y='Total Production',
                    color='State',
                    title="Total Agricultural Production by District",
                    labels={'Total Production': 'Total Production (Tonnes)', 'District': 'District'},
                    hover_data=['State']
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Crop-wise Analysis")
        
        # Define crop selection
        crop_options = sorted(list(crop_names))
        selected_crop = st.selectbox("Select Crop for Analysis", options=crop_options)
        
        # Filter columns for selected crop
        area_col = [col for col in df.columns if 'Area' in col and selected_crop in col]
        production_col = [col for col in df.columns if 'Production' in col and selected_crop in col]
        yield_col = [col for col in df.columns if 'Yield' in col and selected_crop in col]
        
        # Filter by season if available
        seasons = []
        for col in area_col:
            if '_Kharif_' in col:
                seasons.append('Kharif')
            elif '_Rabi_' in col:
                seasons.append('Rabi')
                
        if seasons:
            selected_season = st.radio("Select Season", options=sorted(set(seasons)))
            
            # Update columns based on season
            area_col = [col for col in area_col if selected_season in col]
            production_col = [col for col in production_col if selected_season in col]
            yield_col = [col for col in yield_col if selected_season in col]
        
        if area_col and production_col:
            # Filter data based on previous state/district selections
            crop_df = filter_data(df, selected_states, selected_districts, selected_years)
            
            if not crop_df.empty:
                # Create columns for visualizations
                col1, col2 = st.columns(2)
                
                with col1:
                    # Top 10 states by production
                    state_crop_prod = crop_df.groupby('State')[production_col].sum().reset_index()
                    state_crop_prod.columns = ['State', 'Production']
                    top_states = state_crop_prod.sort_values('Production', ascending=False).head(10)
                    
                    fig = px.bar(
                        top_states,
                        x='State',
                        y='Production',
                        title=f"Top 10 States by {selected_crop} Production",
                        color='State',
                        labels={'Production': 'Production (Tonnes)'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Area vs Production scatter plot
                    scatter_df = crop_df.copy()
                    scatter_df['Area'] = crop_df[area_col].values
                    scatter_df['Production'] = crop_df[production_col].values
                    
                    fig = px.scatter(
                        scatter_df,
                        x='Area',
                        y='Production',
                        color='State',
                        hover_data=['District', 'Year'],
                        title=f"Area vs. Production for {selected_crop}",
                        labels={'Area': 'Area (Hectare)', 'Production': 'Production (Tonnes)'},
                        opacity=0.7,
                        size_max=15
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Production distribution map if data allows
                if yield_col:
                    st.subheader(f"Yield Analysis for {selected_crop}")
                    
                    yield_df = crop_df.copy()
                    yield_df['Yield'] = crop_df[yield_col].values
                    
                    # Remove rows with zero or missing yield
                    yield_df = yield_df[yield_df['Yield'] > 0]
                    
                    if not yield_df.empty:
                        # Yield distribution
                        fig = px.histogram(
                            yield_df,
                            x='Yield',
                            color='State',
                            title=f"Yield Distribution for {selected_crop}",
                            labels={'Yield': 'Yield (Tonne/Hectare)'},
                            nbins=20
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Yield by state boxplot
                        fig = px.box(
                            yield_df,
                            x='State',
                            y='Yield',
                            color='State',
                            title=f"Yield Variation by State for {selected_crop}",
                            labels={'Yield': 'Yield (Tonne/Hectare)'}
                        )
                        fig.update_layout(xaxis={'categoryorder':'total descending'})
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No data available for the selected crop and filters.")
        else:
            st.warning(f"No data available for {selected_crop}.")
    
    with tab3:
        st.subheader("Year-on-Year Trend Analysis")
        
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            trend_states = st.multiselect(
                "Select States for Trend Analysis", 
                options=sorted(df['State'].unique()),
                default=sorted(df['State'].unique())[0]
            )
        
        with col2:
            trend_crop = st.selectbox("Select Crop for Trend Analysis", options=crop_options)
        
        # Filter columns for selected crop
        area_cols = [col for col in df.columns if 'Area' in col and trend_crop in col]
        production_cols = [col for col in df.columns if 'Production' in col and trend_crop in col]
        
        if trend_states and trend_crop and area_cols and production_cols:
            # Filter data
            trend_df = df[df['State'].isin(trend_states)].copy()
            
            if not trend_df.empty:
                # Aggregate data by year
                yearly_data = trend_df.groupby('Year').agg({
                    area_cols[0]: 'sum',
                    production_cols[0]: 'sum'
                }).reset_index()
                
                yearly_data.columns = ['Year', 'Area', 'Production']
                yearly_data['Yield'] = yearly_data['Production'] / yearly_data['Area']
                
                # Create time series plots
                fig = make_subplots(rows=2, cols=1, 
                                   subplot_titles=(f"{trend_crop} Production Over Time", 
                                                  f"{trend_crop} Area & Yield Over Time"),
                                   shared_xaxes=True,
                                   vertical_spacing=0.12)
                
                # Production trend
                fig.add_trace(
                    go.Scatter(x=yearly_data['Year'], y=yearly_data['Production'],
                              mode='lines+markers', name='Production (Tonnes)',
                              line=dict(color='green', width=2),
                              marker=dict(size=8)),
                    row=1, col=1
                )
                
                # Area trend
                fig.add_trace(
                    go.Scatter(x=yearly_data['Year'], y=yearly_data['Area'],
                              mode='lines+markers', name='Area (Hectare)',
                              line=dict(color='blue', width=2),
                              marker=dict(size=8)),
                    row=2, col=1
                )
                
                # Yield trend
                fig.add_trace(
                    go.Scatter(x=yearly_data['Year'], y=yearly_data['Yield'],
                              mode='lines+markers', name='Yield (Tonne/Hectare)',
                              line=dict(color='red', width=2),
                              marker=dict(size=8),
                              yaxis="y2"),
                    row=2, col=1
                )
                
                # Update layout
                fig.update_layout(
                    height=700,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    yaxis=dict(title='Production (Tonnes)'),
                    yaxis2=dict(title='Area (Hectare)'),
                    yaxis3=dict(title='Yield (Tonne/Hectare)', overlaying='y2', side='right')
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # State-wise comparison over time if multiple states selected
                if len(trend_states) > 1:
                    st.subheader(f"State-wise {trend_crop} Production Comparison")
                    
                    # Group by state and year
                    state_year_data = trend_df.groupby(['State', 'Year'])[production_cols].sum().reset_index()
                    state_year_data.columns = ['State', 'Year', 'Production']
                    
                    # Create line chart
                    fig = px.line(
                        state_year_data,
                        x='Year',
                        y='Production',
                        color='State',
                        title=f"State-wise {trend_crop} Production Trends",
                        labels={'Production': 'Production (Tonnes)', 'Year': 'Year'},
                        markers=True
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No trend data available for the selected filters.")
        else:
            st.warning("Please select states and crop for trend analysis.")
    
    with tab4:
        st.subheader("Crop Yield Comparison")
        
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            yield_state = st.selectbox(
                "Select State for Yield Comparison", 
                options=sorted(df['State'].unique())
            )
        
        with col2:
            if yield_state:
                available_districts = sorted(df[df['State'] == yield_state]['District'].unique())
                yield_district = st.selectbox(
                    "Select District", 
                    options=available_districts
                )
            else:
                yield_district = None
                st.warning("Please select a state first")
        
        if yield_state and yield_district:
            # Filter data for selected state and district
            district_df = df[(df['State'] == yield_state) & (df['District'] == yield_district)]
            
            if not district_df.empty:
                # Get all yield columns
                all_yield_cols = [col for col in df.columns if 'Yield' in col]
                
                # Create a dataframe for plotting
                yield_data = []
                
                for _, row in district_df.iterrows():
                    year = row['Year']
                    
                    for col in all_yield_cols:
                        if pd.notna(row[col]) and row[col] > 0:
                            # Extract crop name from column
                            parts = col.split('_')
                            if len(parts) >= 3:
                                crop_name = '_'.join(parts[2:])
                                season = parts[1]
                                
                                yield_data.append({
                                    'Year': year,
                                    'Crop': crop_name,
                                    'Season': season,
                                    'Yield': row[col]
                                })
                
                yield_df = pd.DataFrame(yield_data)
                
                if not yield_df.empty:
                    # Get top crops by average yield
                    top_crops = yield_df.groupby('Crop')['Yield'].mean().sort_values(ascending=False).head(10).index.tolist()
                    top_yield_df = yield_df[yield_df['Crop'].isin(top_crops)]
                    
                    # Create comparison chart
                    fig = px.bar(
                        top_yield_df.groupby('Crop')['Yield'].mean().reset_index().sort_values('Yield', ascending=False),
                        x='Crop',
                        y='Yield',
                        title=f"Top 10 Crops by Average Yield in {yield_district}, {yield_state}",
                        color='Crop',
                        labels={'Yield': 'Average Yield (Tonne/Hectare)'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Yield trends over time for top 5 crops
                    top_5_crops = top_crops[:5]
                    top_5_yield_df = yield_df[yield_df['Crop'].isin(top_5_crops)]
                    
                    fig = px.line(
                        top_5_yield_df,
                        x='Year',
                        y='Yield',
                        color='Crop',
                        title=f"Yield Trends for Top 5 Crops in {yield_district}, {yield_state}",
                        labels={'Yield': 'Yield (Tonne/Hectare)'},
                        markers=True
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Season comparison if data allows
                    if 'Season' in yield_df.columns and len(yield_df['Season'].unique()) > 1:
                        st.subheader("Seasonal Yield Comparison")
                        
                        # Get common crops across seasons
                        season_crops = yield_df.groupby(['Crop', 'Season']).size().reset_index()
                        common_crops = season_crops.groupby('Crop').filter(lambda x: len(x) > 1)['Crop'].unique()
                        
                        if len(common_crops) > 0:
                            seasonal_df = yield_df[yield_df['Crop'].isin(common_crops)]
                            
                            fig = px.box(
                                seasonal_df,
                                x='Crop',
                                y='Yield',
                                color='Season',
                                title=f"Seasonal Yield Comparison in {yield_district}, {yield_state}",
                                labels={'Yield': 'Yield (Tonne/Hectare)'}
                            )
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("No yield data available for the selected district.")
            else:
                st.warning("No data available for the selected state and district.")
    
    with tab5:
        st.subheader("Data Table View")
        
        # Filtering options for the data table
        col1, col2, col3 = st.columns(3)
        with col1:
            table_states = st.multiselect(
                "Filter by States", 
                options=sorted(df['State'].unique()),
                default=[]
            )
        
        with col2:
            if table_states:
                available_districts = sorted(df[df['State'].isin(table_states)]['District'].unique())
                table_districts = st.multiselect(
                    "Filter by Districts", 
                    options=available_districts,
                    default=[]
                )
            else:
                table_districts = []
        
        with col3:
            table_years = st.multiselect(
                "Filter by Years",
                options=sorted(df['Year'].unique()),
                default=[]
            )
        
        # Apply filters
        filtered_table_df = filter_data(df, table_states, table_districts, table_years)
        
        if not filtered_table_df.empty:
            # Options for column selection
            st.subheader("Select Columns to Display")
            
            # Basic columns
            basic_cols = ['State', 'District', 'Year']
            selected_basic_cols = st.multiselect(
                "Basic Columns",
                options=basic_cols,
                default=basic_cols
            )
            
            # Get grouped crop columns
            area_cols = [col for col in filtered_table_df.columns if 'Area' in col]
            production_cols = [col for col in filtered_table_df.columns if 'Production' in col]
            yield_cols = [col for col in filtered_table_df.columns if 'Yield' in col]
            
            # Extract crop names
            crop_column_groups = {}
            for col in area_cols:
                parts = col.split('_')
                if len(parts) >= 3:
                    crop_name = '_'.join(parts[2:])
                    if crop_name not in crop_column_groups:
                        crop_column_groups[crop_name] = []
                    crop_column_groups[crop_name].append(col)
            
            for col in production_cols:
                parts = col.split('_')
                if len(parts) >= 3:
                    crop_name = '_'.join(parts[2:])
                    if crop_name in crop_column_groups:
                        crop_column_groups[crop_name].append(col)
            
            for col in yield_cols:
                parts = col.split('_')
                if len(parts) >= 3:
                    crop_name = '_'.join(parts[2:])
                    if crop_name in crop_column_groups:
                        crop_column_groups[crop_name].append(col)
            
            # Create selectbox for crop columns
            selected_crops = st.multiselect(
                "Select Crops",
                options=sorted(crop_column_groups.keys()),
                default=[]
            )
            
            selected_cols = selected_basic_cols.copy()
            for crop in selected_crops:
                selected_cols.extend(crop_column_groups[crop])
            
            # Display data table with selected columns
            if selected_cols:
                display_df = filtered_table_df[selected_cols].copy()
                
                # Add download button
                csv = display_df.to_csv(index=False)
                b64 = base64.b64encode(csv.encode()).decode()
                href = f'<a href="data:file/csv;base64,{b64}" download="crop_data_export.csv">Download CSV File</a>'
                st.markdown(href, unsafe_allow_html=True)
                
                # Display the data table
                st.dataframe(display_df, use_container_width=True)
                
                # Summary statistics
                if st.checkbox("Show Summary Statistics"):
                    st.subheader("Summary Statistics")
                    
                    # Select numeric columns for summary
                    numeric_cols = display_df.select_dtypes(include=[np.number]).columns.tolist()
                    
                    if numeric_cols:
                        summary_df = display_df[numeric_cols].describe()
                        st.dataframe(summary_df, use_container_width=True)
                    else:
                        st.info("No numeric columns selected for summary statistics.")
            else:
                st.warning("Please select at least one column to display.")
        else:
            st.warning("No data available for the selected filters.")

    # Footer
    st.markdown("---")
    st.markdown("### About this Dashboard")
    
    # Create two columns for the footer
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("This dashboard provides comprehensive analysis of Indian agricultural data. Use the tabs above to explore different aspects of crop production, area under cultivation, and yields across states and districts.")
    
    with col2:
        # Randomly select one of the remaining images for the footer
        import random
        footer_img = random.choice(stock_photos["landscapes"][1:])
        st.image(footer_img, caption="Indian Agricultural Landscape", use_column_width=True)
    
    st.markdown("Developed with Streamlit • Data Source: Ministry of Agriculture & Farmers Welfare, Government of India")
