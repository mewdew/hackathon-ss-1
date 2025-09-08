# Spend Analysis & Taxonomy Recommendation

## Overview

This is a Streamlit-based web application designed for automated spend analysis and taxonomy recommendation. The application processes financial transaction data from CSV/Excel files, applies machine learning techniques to categorize expenses, and provides interactive visualizations to help users understand their spending patterns. The system uses unsupervised learning approaches including TF-IDF vectorization and K-means clustering to automatically suggest expense categories, while also supporting manual taxonomy acceptance and data export capabilities.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web framework for rapid prototyping and deployment
- **State Management**: Session-based state management using Streamlit's built-in session state
- **Layout**: Wide layout with expandable sidebar for file uploads and controls
- **Visualization**: Plotly-based interactive charts and graphs for spend analysis

### Backend Architecture
- **Modular Design**: Separation of concerns through utility modules:
  - `DataProcessor`: Handles file loading, validation, and preprocessing
  - `MLCategorizer`: Implements machine learning-based categorization logic
  - `SpendVisualizer`: Manages chart creation and data visualization
- **Data Processing Pipeline**: Sequential processing from raw data upload through categorization to visualization
- **Column Mapping**: Flexible column detection system to handle various CSV/Excel formats

### Machine Learning Components
- **Text Processing**: TF-IDF vectorization for transaction description analysis
- **Clustering**: K-means clustering for automatic category discovery
- **Similarity Matching**: Cosine similarity for predefined category matching
- **Predefined Categories**: Rule-based categorization system with 14+ common expense categories
- **Hybrid Approach**: Combination of supervised (predefined) and unsupervised (clustering) methods

### Data Flow Architecture
1. **Input Layer**: File upload handling for CSV/Excel formats with encoding detection
2. **Processing Layer**: Data validation, column mapping, and standardization
3. **Analysis Layer**: ML-based categorization and taxonomy recommendation
4. **Visualization Layer**: Interactive chart generation and data export
5. **State Layer**: Session state management for user interactions and data persistence

### Error Handling & Validation
- **File Format Support**: Multi-format support with fallback encoding detection
- **Data Validation**: Required column detection and missing data handling
- **Exception Management**: Graceful error handling with user-friendly error messages
- **Data Quality Checks**: Empty file detection and column mapping validation

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework and UI components
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing and array operations

### Machine Learning Stack
- **Scikit-learn**: TF-IDF vectorization, K-means clustering, and similarity calculations
- **Feature Extraction**: Text processing and vectorization capabilities
- **Clustering Algorithms**: Unsupervised learning for category discovery

### Visualization Framework
- **Plotly**: Interactive charting library for data visualization
- **Plotly Express**: Simplified plotting interface
- **Plotly Graph Objects**: Advanced chart customization

### Data Processing
- **File Handling**: CSV and Excel file processing with encoding support
- **Date/Time Processing**: Transaction date parsing and formatting
- **Text Processing**: Regular expressions for data cleaning and categorization

### Runtime Environment
- **Python**: Core runtime environment
- **No Database**: File-based data processing without persistent storage
- **No Authentication**: Single-user application without login requirements
- **No External APIs**: Self-contained processing without third-party service calls