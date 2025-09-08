import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

class SpendVisualizer:
    """Creates interactive visualizations for spend analysis."""
    
    def __init__(self):
        self.color_palette = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
            '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5'
        ]
    
    def create_category_overview(self, df):
        """Create category overview with pie chart and bar chart."""
        if 'category' not in df.columns:
            return self._create_empty_chart("No category data available")
        
        # Aggregate data by category
        category_summary = df.groupby('category').agg({
            'amount': ['sum', 'count', 'mean']
        }).round(2)
        
        category_summary.columns = ['Total_Amount', 'Transaction_Count', 'Avg_Amount']
        category_summary = category_summary.reset_index()
        category_summary = category_summary.sort_values('Total_Amount', ascending=False)
        
        # Create subplot with pie chart and bar chart
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Spend by Category (Amount)', 
                'Transactions by Category (Count)',
                'Average Transaction Amount by Category',
                'Category Performance Matrix'
            ),
            specs=[
                [{"type": "pie"}, {"type": "bar"}],
                [{"type": "bar"}, {"type": "scatter"}]
            ]
        )
        
        # Pie chart for total amounts
        fig.add_trace(
            go.Pie(
                labels=category_summary['category'],
                values=category_summary['Total_Amount'],
                name="Amount",
                hovertemplate="<b>%{label}</b><br>Amount: $%{value:,.2f}<br>Percentage: %{percent}<extra></extra>",
                showlegend=True
            ),
            row=1, col=1
        )
        
        # Bar chart for transaction counts
        fig.add_trace(
            go.Bar(
                x=category_summary['category'],
                y=category_summary['Transaction_Count'],
                name="Count",
                hovertemplate="<b>%{x}</b><br>Transactions: %{y}<extra></extra>",
                marker_color=self.color_palette[1],
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Bar chart for average amounts
        fig.add_trace(
            go.Bar(
                x=category_summary['category'],
                y=category_summary['Avg_Amount'],
                name="Avg Amount",
                hovertemplate="<b>%{x}</b><br>Avg Amount: $%{y:,.2f}<extra></extra>",
                marker_color=self.color_palette[2],
                showlegend=False
            ),
            row=2, col=1
        )
        
        # Scatter plot: transaction count vs average amount
        fig.add_trace(
            go.Scatter(
                x=category_summary['Transaction_Count'],
                y=category_summary['Avg_Amount'],
                text=category_summary['category'],
                mode='markers+text',
                textposition='top center',
                name="Performance",
                hovertemplate="<b>%{text}</b><br>Count: %{x}<br>Avg: $%{y:,.2f}<extra></extra>",
                marker=dict(
                    size=category_summary['Total_Amount'] / category_summary['Total_Amount'].max() * 50 + 10,
                    color=category_summary['Total_Amount'],
                    colorscale='viridis',
                    showscale=True,
                    colorbar=dict(title="Total Amount")
                ),
                showlegend=False
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text="Category Analysis Overview",
            title_x=0.5,
            showlegend=True
        )
        
        # Update x-axis labels for readability
        fig.update_xaxes(tickangle=-45, row=1, col=2)
        fig.update_xaxes(tickangle=-45, row=2, col=1)
        
        return fig
    
    def create_time_series(self, df):
        """Create time series visualization of spending patterns."""
        # Daily spending trend
        daily_spend = df.groupby('date')['amount'].sum().reset_index()
        
        # Monthly spending trend
        df['year_month'] = df['date'].dt.to_period('M')
        monthly_spend = df.groupby('year_month')['amount'].sum().reset_index()
        monthly_spend['year_month_str'] = monthly_spend['year_month'].astype(str)
        
        # Create subplot
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                'Daily Spending Trend',
                'Monthly Spending Trend', 
                'Spending by Category Over Time'
            ),
            vertical_spacing=0.08
        )
        
        # Daily trend
        fig.add_trace(
            go.Scatter(
                x=daily_spend['date'],
                y=daily_spend['amount'],
                mode='lines+markers',
                name='Daily Spend',
                line=dict(color=self.color_palette[0]),
                hovertemplate="Date: %{x}<br>Amount: $%{y:,.2f}<extra></extra>"
            ),
            row=1, col=1
        )
        
        # Monthly trend
        fig.add_trace(
            go.Bar(
                x=monthly_spend['year_month_str'],
                y=monthly_spend['amount'],
                name='Monthly Spend',
                marker_color=self.color_palette[1],
                hovertemplate="Month: %{x}<br>Amount: $%{y:,.2f}<extra></extra>"
            ),
            row=2, col=1
        )
        
        # Category spending over time (if category data exists)
        if 'category' in df.columns:
            category_time = df.groupby(['year_month', 'category'])['amount'].sum().reset_index()
            category_time['year_month_str'] = category_time['year_month'].astype(str)
            
            categories = category_time['category'].unique()
            for i, category in enumerate(categories[:10]):  # Limit to top 10 categories
                cat_data = category_time[category_time['category'] == category]
                fig.add_trace(
                    go.Scatter(
                        x=cat_data['year_month_str'],
                        y=cat_data['amount'],
                        mode='lines+markers',
                        name=category,
                        line=dict(color=self.color_palette[i % len(self.color_palette)]),
                        hovertemplate=f"<b>{category}</b><br>Month: %{{x}}<br>Amount: $%{{y:,.2f}}<extra></extra>"
                    ),
                    row=3, col=1
                )
        
        fig.update_layout(
            height=900,
            title_text="Spending Trends Over Time",
            title_x=0.5,
            showlegend=True
        )
        
        return fig
    
    def create_top_vendors(self, df):
        """Create visualization for top vendors/descriptions."""
        # Top vendors by total spend
        vendor_spend = df.groupby('description').agg({
            'amount': ['sum', 'count', 'mean']
        }).round(2)
        
        vendor_spend.columns = ['Total_Amount', 'Transaction_Count', 'Avg_Amount']
        vendor_spend = vendor_spend.reset_index()
        vendor_spend = vendor_spend.sort_values('Total_Amount', ascending=False).head(20)
        
        # Create subplot
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Top Vendors by Total Spend',
                'Top Vendors by Transaction Count',
                'Top Vendors by Average Transaction',
                'Vendor Frequency vs Amount'
            )
        )
        
        # Top vendors by amount
        fig.add_trace(
            go.Bar(
                y=vendor_spend['description'][:15],
                x=vendor_spend['Total_Amount'][:15],
                orientation='h',
                name='Total Amount',
                marker_color=self.color_palette[0],
                hovertemplate="<b>%{y}</b><br>Total: $%{x:,.2f}<extra></extra>"
            ),
            row=1, col=1
        )
        
        # Top vendors by count
        vendor_count = vendor_spend.sort_values('Transaction_Count', ascending=False).head(15)
        fig.add_trace(
            go.Bar(
                y=vendor_count['description'],
                x=vendor_count['Transaction_Count'],
                orientation='h',
                name='Transaction Count',
                marker_color=self.color_palette[1],
                hovertemplate="<b>%{y}</b><br>Count: %{x}<extra></extra>"
            ),
            row=1, col=2
        )
        
        # Top vendors by average
        vendor_avg = vendor_spend.sort_values('Avg_Amount', ascending=False).head(15)
        fig.add_trace(
            go.Bar(
                y=vendor_avg['description'],
                x=vendor_avg['Avg_Amount'],
                orientation='h',
                name='Average Amount',
                marker_color=self.color_palette[2],
                hovertemplate="<b>%{y}</b><br>Average: $%{x:,.2f}<extra></extra>"
            ),
            row=2, col=1
        )
        
        # Scatter plot: frequency vs amount
        fig.add_trace(
            go.Scatter(
                x=vendor_spend['Transaction_Count'],
                y=vendor_spend['Total_Amount'],
                text=vendor_spend['description'],
                mode='markers',
                name='Vendor Performance',
                hovertemplate="<b>%{text}</b><br>Count: %{x}<br>Total: $%{y:,.2f}<extra></extra>",
                marker=dict(
                    size=vendor_spend['Avg_Amount'] / vendor_spend['Avg_Amount'].max() * 30 + 5,
                    color=vendor_spend['Avg_Amount'],
                    colorscale='plasma',
                    showscale=True,
                    colorbar=dict(title="Avg Amount")
                )
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            title_text="Top Vendors Analysis",
            title_x=0.5,
            showlegend=False
        )
        
        return fig
    
    def create_amount_distribution(self, df):
        """Create amount distribution visualizations."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Amount Distribution (Histogram)',
                'Amount Distribution (Box Plot)',
                'Spending by Day of Week',
                'Amount Distribution by Category'
            )
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=df['amount'],
                nbinsx=50,
                name='Amount Distribution',
                marker_color=self.color_palette[0],
                hovertemplate="Amount Range: $%{x}<br>Count: %{y}<extra></extra>"
            ),
            row=1, col=1
        )
        
        # Box plot
        fig.add_trace(
            go.Box(
                y=df['amount'],
                name='Amount Distribution',
                marker_color=self.color_palette[1],
                hovertemplate="Amount: $%{y:,.2f}<extra></extra>"
            ),
            row=1, col=2
        )
        
        # Spending by day of week
        if 'day_of_week' in df.columns:
            dow_spend = df.groupby('day_of_week')['amount'].sum().reset_index()
            # Order days properly
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dow_spend['day_of_week'] = pd.Categorical(dow_spend['day_of_week'], categories=day_order, ordered=True)
            dow_spend = dow_spend.sort_values('day_of_week')
            
            fig.add_trace(
                go.Bar(
                    x=dow_spend['day_of_week'],
                    y=dow_spend['amount'],
                    name='Day of Week',
                    marker_color=self.color_palette[2],
                    hovertemplate="<b>%{x}</b><br>Total: $%{y:,.2f}<extra></extra>"
                ),
                row=2, col=1
            )
        
        # Amount distribution by category
        if 'category' in df.columns:
            categories = df['category'].unique()[:10]  # Limit to top 10
            for i, category in enumerate(categories):
                cat_data = df[df['category'] == category]
                fig.add_trace(
                    go.Box(
                        y=cat_data['amount'],
                        name=category,
                        marker_color=self.color_palette[i % len(self.color_palette)],
                        hovertemplate=f"<b>{category}</b><br>Amount: $%{{y:,.2f}}<extra></extra>"
                    ),
                    row=2, col=2
                )
        
        fig.update_layout(
            height=800,
            title_text="Amount Distribution Analysis",
            title_x=0.5,
            showlegend=True
        )
        
        return fig
    
    def create_basic_time_series(self, df):
        """Create basic time series for raw data preview."""
        daily_spend = df.groupby('date')['amount'].sum().reset_index()
        
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=daily_spend['date'],
                y=daily_spend['amount'],
                mode='lines+markers',
                name='Daily Spending',
                line=dict(color=self.color_palette[0], width=2),
                marker=dict(size=6),
                hovertemplate="Date: %{x}<br>Amount: $%{y:,.2f}<extra></extra>"
            )
        )
        
        fig.update_layout(
            title='Daily Spending Overview',
            xaxis_title='Date',
            yaxis_title='Amount ($)',
            height=400,
            hovermode='x unified'
        )
        
        return fig
    
    def _create_empty_chart(self, message):
        """Create an empty chart with a message."""
        fig = go.Figure()
        
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            xanchor='center', yanchor='middle',
            font=dict(size=16, color="gray")
        )
        
        fig.update_layout(
            height=400,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False)
        )
        
        return fig
