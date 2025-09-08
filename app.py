import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import io
from utils.data_processor import DataProcessor
from utils.ml_categorizer import MLCategorizer
from utils.visualizer import SpendVisualizer

# Page configuration
st.set_page_config(
    page_title="Spend Analysis & Taxonomy Recommendation",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'raw_data' not in st.session_state:
    st.session_state.raw_data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'recommendations' not in st.session_state:
    st.session_state.recommendations = None
if 'accepted_taxonomy' not in st.session_state:
    st.session_state.accepted_taxonomy = None
if 'categorized_data' not in st.session_state:
    st.session_state.categorized_data = None

# Initialize components
data_processor = DataProcessor()
ml_categorizer = MLCategorizer()
visualizer = SpendVisualizer()

# Main title
st.title("💰 Spend Analysis & Taxonomy Recommendation")
st.markdown("Upload your spend data to get automated taxonomy recommendations and visualize your spending patterns.")

# Sidebar for data upload
with st.sidebar:
    st.header("📁 Data Upload")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=['csv', 'xlsx', 'xls'],
        help="Upload your spend data file containing transactions"
    )
    
    if uploaded_file is not None:
        try:
            # Process uploaded file
            with st.spinner("Processing uploaded file..."):
                raw_data = data_processor.load_file(uploaded_file)
                
                if raw_data is not None:
                    st.session_state.raw_data = raw_data
                    
                    # Validate and process data
                    processed_data = data_processor.validate_and_process(raw_data)
                    
                    if processed_data is not None:
                        st.session_state.processed_data = processed_data
                        st.success(f"✅ Successfully loaded {len(processed_data)} transactions")
                        
                        # Display data summary
                        st.subheader("📊 Data Summary")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Total Transactions", len(processed_data))
                            st.metric("Date Range", f"{processed_data['date'].min().strftime('%Y-%m-%d')} to {processed_data['date'].max().strftime('%Y-%m-%d')}")
                        with col2:
                            st.metric("Total Amount", f"${processed_data['amount'].sum():,.2f}")
                            st.metric("Unique Vendors", processed_data['description'].nunique())
                    
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")

# Main content area
if st.session_state.processed_data is not None:
    # Create tabs
    tab1, tab2 = st.tabs(["🔍 Taxonomy Recommendation", "📈 Spend Visualization"])
    
    with tab1:
        st.header("🔍 Taxonomy Recommendation")
        
        # Generate recommendations if not already done
        if st.session_state.recommendations is None:
            if st.button("🚀 Generate Taxonomy Recommendations", type="primary"):
                with st.spinner("Analyzing spend patterns and generating recommendations..."):
                    recommendations = ml_categorizer.generate_recommendations(st.session_state.processed_data)
                    st.session_state.recommendations = recommendations
                    st.success("✅ Taxonomy recommendations generated!")
                    st.rerun()
        
        # Display recommendations
        if st.session_state.recommendations is not None:
            st.subheader("📋 Recommended Categories")
            
            # Create columns for better layout
            col1, col2 = st.columns([2, 1])
            
            with col1:
                # Display recommendations in an interactive table
                recommendations_df = pd.DataFrame(st.session_state.recommendations)
                
                # Add acceptance status column
                if 'accepted' not in recommendations_df.columns:
                    recommendations_df['accepted'] = True
                
                # Display editable dataframe
                edited_recommendations = st.data_editor(
                    recommendations_df,
                    column_config={
                        "category": st.column_config.TextColumn("Category", help="Recommended category name"),
                        "confidence": st.column_config.NumberColumn("Confidence", format="%.2f", help="ML confidence score"),
                        "sample_transactions": st.column_config.TextColumn("Sample Transactions", help="Example transactions for this category"),
                        "accepted": st.column_config.CheckboxColumn("Accept", help="Accept this category recommendation")
                    },
                    hide_index=True,
                    use_container_width=True
                )
                
                # Update session state with edited recommendations
                st.session_state.recommendations = edited_recommendations.to_dict('records')
            
            with col2:
                st.subheader("🎯 Recommendation Stats")
                total_categories = len(recommendations_df)
                high_confidence = len(recommendations_df[recommendations_df['confidence'] > 0.8])
                medium_confidence = len(recommendations_df[(recommendations_df['confidence'] > 0.6) & (recommendations_df['confidence'] <= 0.8)])
                low_confidence = len(recommendations_df[recommendations_df['confidence'] <= 0.6])
                
                st.metric("Total Categories", total_categories)
                st.metric("High Confidence (>80%)", high_confidence)
                st.metric("Medium Confidence (60-80%)", medium_confidence)
                st.metric("Low Confidence (<60%)", low_confidence)
            
            # Apply taxonomy button
            st.divider()
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                if st.button("✅ Apply Accepted Taxonomy", type="primary"):
                    with st.spinner("Applying taxonomy to transactions..."):
                        # Filter accepted recommendations
                        accepted_recommendations = [rec for rec in st.session_state.recommendations if rec['accepted']]
                        
                        if accepted_recommendations:
                            # Apply categorization
                            categorized_data = ml_categorizer.apply_taxonomy(
                                st.session_state.processed_data, 
                                accepted_recommendations
                            )
                            st.session_state.categorized_data = categorized_data
                            st.session_state.accepted_taxonomy = accepted_recommendations
                            st.success(f"✅ Applied taxonomy to {len(categorized_data)} transactions!")
                        else:
                            st.warning("⚠️ No categories accepted. Please accept at least one recommendation.")
            
            with col2:
                if st.button("🔄 Regenerate Recommendations"):
                    st.session_state.recommendations = None
                    st.rerun()
            
            with col3:
                if st.session_state.recommendations:
                    # Export recommendations
                    recommendations_csv = pd.DataFrame(st.session_state.recommendations).to_csv(index=False)
                    st.download_button(
                        label="📥 Export Recommendations",
                        data=recommendations_csv,
                        file_name=f"taxonomy_recommendations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
    
    with tab2:
        st.header("📈 Spend Visualization")
        
        if st.session_state.categorized_data is not None:
            # Create visualization controls
            col1, col2, col3 = st.columns(3)
            
            with col1:
                chart_type = st.selectbox(
                    "📊 Chart Type",
                    ["Category Overview", "Time Series", "Top Vendors", "Amount Distribution"]
                )
            
            with col2:
                date_range = st.date_input(
                    "📅 Date Range",
                    value=(st.session_state.categorized_data['date'].min(), st.session_state.categorized_data['date'].max()),
                    min_value=st.session_state.categorized_data['date'].min(),
                    max_value=st.session_state.categorized_data['date'].max()
                )
            
            with col3:
                if 'category' in st.session_state.categorized_data.columns:
                    categories = st.multiselect(
                        "🏷️ Filter Categories",
                        options=st.session_state.categorized_data['category'].unique(),
                        default=st.session_state.categorized_data['category'].unique()
                    )
                else:
                    categories = []
            
            # Filter data based on selections
            filtered_data = st.session_state.categorized_data.copy()
            
            if len(date_range) == 2:
                filtered_data = filtered_data[
                    (filtered_data['date'] >= pd.Timestamp(date_range[0])) &
                    (filtered_data['date'] <= pd.Timestamp(date_range[1]))
                ]
            
            if categories and 'category' in filtered_data.columns:
                filtered_data = filtered_data[filtered_data['category'].isin(categories)]
            
            # Generate visualizations
            if not filtered_data.empty:
                if chart_type == "Category Overview":
                    fig = visualizer.create_category_overview(filtered_data)
                    st.plotly_chart(fig, use_container_width=True)
                    
                elif chart_type == "Time Series":
                    fig = visualizer.create_time_series(filtered_data)
                    st.plotly_chart(fig, use_container_width=True)
                    
                elif chart_type == "Top Vendors":
                    fig = visualizer.create_top_vendors(filtered_data)
                    st.plotly_chart(fig, use_container_width=True)
                    
                elif chart_type == "Amount Distribution":
                    fig = visualizer.create_amount_distribution(filtered_data)
                    st.plotly_chart(fig, use_container_width=True)
                
                # Display summary metrics
                st.divider()
                st.subheader("📊 Summary Metrics")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Spend", f"${filtered_data['amount'].sum():,.2f}")
                with col2:
                    st.metric("Transactions", len(filtered_data))
                with col3:
                    st.metric("Avg Transaction", f"${filtered_data['amount'].mean():,.2f}")
                with col4:
                    if 'category' in filtered_data.columns:
                        st.metric("Categories", filtered_data['category'].nunique())
                
                # Detailed data table
                st.subheader("📋 Detailed Transaction Data")
                st.dataframe(
                    filtered_data.sort_values('date', ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
                
                # Export functionality
                st.divider()
                col1, col2 = st.columns(2)
                
                with col1:
                    # Export categorized data
                    categorized_csv = filtered_data.to_csv(index=False)
                    st.download_button(
                        label="📥 Export Categorized Data",
                        data=categorized_csv,
                        file_name=f"categorized_spend_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                
                with col2:
                    # Export summary report
                    if 'category' in filtered_data.columns:
                        summary_data = filtered_data.groupby('category').agg({
                            'amount': ['sum', 'count', 'mean'],
                            'date': ['min', 'max']
                        }).round(2)
                        summary_data.columns = ['Total_Amount', 'Transaction_Count', 'Avg_Amount', 'First_Transaction', 'Last_Transaction']
                        summary_csv = summary_data.to_csv()
                        
                        st.download_button(
                            label="📥 Export Summary Report",
                            data=summary_csv,
                            file_name=f"spend_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
            else:
                st.warning("⚠️ No data available for the selected filters.")
                
        else:
            st.info("ℹ️ Please apply taxonomy recommendations first to visualize categorized spend data.")
            
            # Show basic visualization of raw data
            if st.session_state.processed_data is not None:
                st.subheader("📊 Raw Data Preview")
                
                # Basic metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Spend", f"${st.session_state.processed_data['amount'].sum():,.2f}")
                with col2:
                    st.metric("Transactions", len(st.session_state.processed_data))
                with col3:
                    st.metric("Date Range", f"{(st.session_state.processed_data['date'].max() - st.session_state.processed_data['date'].min()).days} days")
                
                # Basic time series chart
                fig = visualizer.create_basic_time_series(st.session_state.processed_data)
                st.plotly_chart(fig, use_container_width=True)

else:
    # Welcome screen
    st.markdown("""
    ## 👋 Welcome to the Spend Analysis Application
    
    This application helps you:
    
    1. **📁 Upload** your spend data (CSV or Excel format)
    2. **🤖 Analyze** spending patterns using machine learning
    3. **🏷️ Categorize** transactions automatically
    4. **📊 Visualize** your spending with interactive charts
    5. **📥 Export** categorized data and insights
    
    ### 🚀 Getting Started
    
    1. Use the sidebar to upload your spend data file
    2. Ensure your data includes columns for:
       - Transaction descriptions/vendor names
       - Transaction amounts
       - Transaction dates
    3. Review and accept the AI-generated taxonomy recommendations
    4. Explore your categorized spending with interactive visualizations
    
    ### 📋 Supported File Formats
    - CSV (.csv)
    - Excel (.xlsx, .xls)
    
    ### 🔍 Expected Data Columns
    The application will automatically detect columns, but works best with:
    - **Description/Vendor**: Transaction description or vendor name
    - **Amount**: Transaction amount (positive for expenses)
    - **Date**: Transaction date
    """)
    
    # Sample data format
    st.subheader("📝 Sample Data Format")
    sample_data = pd.DataFrame({
        'Date': ['2024-01-15', '2024-01-16', '2024-01-17'],
        'Description': ['Office Supplies Inc', 'Software License', 'Business Lunch'],
        'Amount': [234.50, 1200.00, 85.75],
        'Vendor': ['Office Supplies Inc', 'TechCorp', 'Restaurant ABC']
    })
    st.dataframe(sample_data, use_container_width=True, hide_index=True)
