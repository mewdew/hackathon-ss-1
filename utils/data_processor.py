import pandas as pd
import numpy as np
from datetime import datetime
import re
import streamlit as st

class DataProcessor:
    """Handles data loading, validation, and preprocessing for spend analysis."""
    
    def __init__(self):
        self.required_columns = ['description', 'amount', 'date']
        self.column_mappings = {
            # Common variations for description/vendor
            'description': ['description', 'desc', 'vendor', 'merchant', 'payee', 'transaction_description', 'memo'],
            # Common variations for amount
            'amount': ['amount', 'amt', 'value', 'cost', 'price', 'total', 'transaction_amount', 'debit', 'credit'],
            # Common variations for date
            'date': ['date', 'transaction_date', 'trans_date', 'posted_date', 'effective_date', 'timestamp']
        }
    
    def load_file(self, uploaded_file):
        """Load data from uploaded CSV or Excel file."""
        try:
            file_extension = uploaded_file.name.split('.')[-1].lower()
            
            if file_extension == 'csv':
                # Try different encodings for CSV files
                try:
                    df = pd.read_csv(uploaded_file, encoding='utf-8')
                except UnicodeDecodeError:
                    uploaded_file.seek(0)  # Reset file pointer
                    df = pd.read_csv(uploaded_file, encoding='latin-1')
                    
            elif file_extension in ['xlsx', 'xls']:
                df = pd.read_excel(uploaded_file)
            else:
                st.error(f"Unsupported file format: {file_extension}")
                return None
                
            if df.empty:
                st.error("The uploaded file is empty.")
                return None
                
            return df
            
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
            return None
    
    def detect_columns(self, df):
        """Automatically detect required columns based on common naming patterns."""
        detected_columns = {}
        df_columns_lower = [col.lower().strip() for col in df.columns]
        
        for required_col, possible_names in self.column_mappings.items():
            detected_column = None
            
            # Look for exact matches first
            for possible_name in possible_names:
                if possible_name.lower() in df_columns_lower:
                    index = df_columns_lower.index(possible_name.lower())
                    detected_column = df.columns[index]
                    break
            
            # If no exact match, look for partial matches
            if not detected_column:
                for possible_name in possible_names:
                    for col in df.columns:
                        if possible_name.lower() in col.lower():
                            detected_column = col
                            break
                    if detected_column:
                        break
            
            detected_columns[required_col] = detected_column
        
        return detected_columns
    
    def validate_and_process(self, df):
        """Validate and process the loaded data."""
        try:
            # Detect columns
            detected_columns = self.detect_columns(df)
            
            # Check if all required columns are detected
            missing_columns = [col for col, detected in detected_columns.items() if detected is None]
            
            if missing_columns:
                st.error(f"Could not detect the following required columns: {', '.join(missing_columns)}")
                st.info("Please ensure your data contains columns for transaction description, amount, and date.")
                
                # Show available columns to help user
                st.write("Available columns in your file:")
                st.write(list(df.columns))
                return None
            
            # Create processed dataframe with standardized column names
            processed_df = pd.DataFrame()
            processed_df['description'] = df[detected_columns['description']].astype(str)
            processed_df['amount'] = pd.to_numeric(df[detected_columns['amount']], errors='coerce')
            
            # Process date column
            processed_df['date'] = self._process_date_column(df[detected_columns['date']])
            
            # Remove rows with invalid data
            initial_count = len(processed_df)
            processed_df = processed_df.dropna(subset=['amount', 'date'])
            processed_df = processed_df[processed_df['amount'] != 0]  # Remove zero amounts
            
            if len(processed_df) < initial_count:
                st.warning(f"Removed {initial_count - len(processed_df)} rows with invalid data (missing amounts, dates, or zero amounts).")
            
            if processed_df.empty:
                st.error("No valid data remaining after cleaning. Please check your data format.")
                return None
            
            # Clean description field
            processed_df['description'] = processed_df['description'].apply(self._clean_description)
            
            # Add additional fields for analysis
            processed_df['amount_abs'] = processed_df['amount'].abs()
            processed_df['year'] = processed_df['date'].dt.year
            processed_df['month'] = processed_df['date'].dt.month
            processed_df['day_of_week'] = processed_df['date'].dt.day_name()
            
            # Sort by date
            processed_df = processed_df.sort_values('date').reset_index(drop=True)
            
            return processed_df
            
        except Exception as e:
            st.error(f"Error processing data: {str(e)}")
            return None
    
    def _process_date_column(self, date_series):
        """Process and standardize date column."""
        try:
            # Try to parse dates with pandas
            parsed_dates = pd.to_datetime(date_series, errors='coerce', infer_datetime_format=True)
            
            # If some dates couldn't be parsed, try different formats
            if parsed_dates.isna().any():
                # Common date formats to try
                date_formats = [
                    '%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y', '%m-%d-%Y', '%d-%m-%Y',
                    '%Y/%m/%d', '%m/%d/%y', '%d/%m/%y', '%m-%d-%y', '%d-%m-%y'
                ]
                
                for date_format in date_formats:
                    try:
                        new_parsed = pd.to_datetime(date_series, format=date_format, errors='coerce')
                        # Use this format if it parsed more dates successfully
                        if new_parsed.notna().sum() > parsed_dates.notna().sum():
                            parsed_dates = new_parsed
                    except:
                        continue
            
            return parsed_dates
            
        except Exception as e:
            st.error(f"Error parsing dates: {str(e)}")
            return pd.Series([pd.NaT] * len(date_series))
    
    def _clean_description(self, description):
        """Clean and standardize transaction descriptions."""
        if pd.isna(description):
            return "Unknown"
        
        # Convert to string and strip whitespace
        description = str(description).strip()
        
        # Remove common prefixes/suffixes
        prefixes_to_remove = [
            'DEBIT CARD PURCHASE',
            'CREDIT CARD PURCHASE', 
            'PURCHASE AUTHORIZED ON',
            'RECURRING PAYMENT',
            'AUTOMATIC PAYMENT',
            'ELECTRONIC PAYMENT',
            'ONLINE PAYMENT',
            'POS PURCHASE',
            'ATM WITHDRAWAL'
        ]
        
        description_upper = description.upper()
        for prefix in prefixes_to_remove:
            if description_upper.startswith(prefix):
                description = description[len(prefix):].strip()
                break
        
        # Remove extra whitespace and standardize
        description = re.sub(r'\s+', ' ', description)
        
        # Remove location/date patterns
        description = re.sub(r'\d{2}/\d{2}(/\d{2,4})?', '', description)  # Remove dates
        description = re.sub(r'#\d+', '', description)  # Remove reference numbers
        description = re.sub(r'\*+', '', description)  # Remove asterisks
        
        # Final cleanup
        description = description.strip()
        
        return description if description else "Unknown"
    
    def get_data_summary(self, df):
        """Generate summary statistics for the processed data."""
        if df is None or df.empty:
            return None
        
        summary = {
            'total_transactions': len(df),
            'total_amount': df['amount'].sum(),
            'average_amount': df['amount'].mean(),
            'median_amount': df['amount'].median(),
            'date_range': {
                'start': df['date'].min(),
                'end': df['date'].max(),
                'days': (df['date'].max() - df['date'].min()).days
            },
            'unique_descriptions': df['description'].nunique(),
            'amount_distribution': {
                'min': df['amount'].min(),
                'max': df['amount'].max(),
                'std': df['amount'].std()
            }
        }
        
        return summary
