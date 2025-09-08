import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import re
from collections import defaultdict
import streamlit as st

class MLCategorizer:
    """Machine learning-based categorizer for spend taxonomy recommendations."""
    
    def __init__(self):
        self.predefined_categories = {
            'office_supplies': ['office', 'supplies', 'staples', 'depot', 'paper', 'pen', 'pencil', 'folder', 'binder'],
            'software': ['software', 'license', 'subscription', 'saas', 'microsoft', 'adobe', 'google', 'cloud'],
            'travel': ['airline', 'hotel', 'uber', 'lyft', 'taxi', 'rental', 'car', 'flight', 'booking', 'expedia'],
            'meals_entertainment': ['restaurant', 'lunch', 'dinner', 'coffee', 'starbucks', 'food', 'catering'],
            'professional_services': ['consulting', 'legal', 'accounting', 'law', 'attorney', 'consultant', 'advisory'],
            'marketing': ['marketing', 'advertising', 'ad', 'google ads', 'facebook', 'social', 'promotion'],
            'utilities': ['electric', 'gas', 'water', 'internet', 'phone', 'utility', 'power', 'telecom'],
            'equipment': ['equipment', 'computer', 'laptop', 'monitor', 'printer', 'hardware', 'machinery'],
            'rent_facilities': ['rent', 'lease', 'facility', 'building', 'office space', 'warehouse'],
            'insurance': ['insurance', 'coverage', 'policy', 'premium', 'liability', 'health', 'auto'],
            'banking_fees': ['fee', 'bank', 'service charge', 'overdraft', 'wire', 'transfer', 'atm'],
            'training_education': ['training', 'education', 'course', 'seminar', 'workshop', 'certification'],
            'maintenance_repairs': ['maintenance', 'repair', 'fix', 'service', 'cleaning', 'janitorial'],
            'telecommunications': ['phone', 'mobile', 'cell', 'internet', 'broadband', 'wifi', 'data']
        }
        
        self.category_display_names = {
            'office_supplies': 'Office Supplies',
            'software': 'Software & Licenses',
            'travel': 'Travel & Transportation',
            'meals_entertainment': 'Meals & Entertainment',
            'professional_services': 'Professional Services',
            'marketing': 'Marketing & Advertising',
            'utilities': 'Utilities',
            'equipment': 'Equipment & Hardware',
            'rent_facilities': 'Rent & Facilities',
            'insurance': 'Insurance',
            'banking_fees': 'Banking & Fees',
            'training_education': 'Training & Education',
            'maintenance_repairs': 'Maintenance & Repairs',
            'telecommunications': 'Telecommunications'
        }
    
    def generate_recommendations(self, df):
        """Generate taxonomy recommendations based on transaction data."""
        try:
            # Prepare text data for analysis
            descriptions = df['description'].fillna('').astype(str)
            
            # Combine with amount patterns for better categorization
            text_features = self._prepare_text_features(descriptions, df['amount'])
            
            # Rule-based categorization first
            rule_based_categories = self._apply_rule_based_categorization(descriptions)
            
            # ML-based clustering for uncategorized transactions
            ml_categories = self._apply_ml_clustering(text_features, descriptions)
            
            # Combine and rank recommendations
            recommendations = self._combine_and_rank_categories(
                rule_based_categories, ml_categories, descriptions, df['amount']
            )
            
            return recommendations
            
        except Exception as e:
            st.error(f"Error generating recommendations: {str(e)}")
            return []
    
    def _prepare_text_features(self, descriptions, amounts):
        """Prepare text features for ML analysis."""
        features = []
        
        for desc, amount in zip(descriptions, amounts):
            # Clean and process description
            cleaned_desc = self._clean_text_for_analysis(desc)
            
            # Add amount-based features
            if amount < 50:
                cleaned_desc += " small_amount"
            elif amount < 500:
                cleaned_desc += " medium_amount"
            elif amount < 2000:
                cleaned_desc += " large_amount"
            else:
                cleaned_desc += " very_large_amount"
            
            features.append(cleaned_desc)
        
        return features
    
    def _clean_text_for_analysis(self, text):
        """Clean text for better ML analysis."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove very short words (less than 3 characters)
        words = [word for word in text.split() if len(word) >= 3]
        
        return ' '.join(words)
    
    def _apply_rule_based_categorization(self, descriptions):
        """Apply rule-based categorization using predefined patterns."""
        categorized = defaultdict(list)
        
        for idx, description in enumerate(descriptions):
            desc_lower = description.lower()
            best_category = None
            best_score = 0
            
            # Check against predefined categories
            for category, keywords in self.predefined_categories.items():
                score = 0
                for keyword in keywords:
                    if keyword in desc_lower:
                        score += 1
                
                # Normalize score by number of keywords
                normalized_score = score / len(keywords) if keywords else 0
                
                if normalized_score > best_score and normalized_score > 0.1:
                    best_score = normalized_score
                    best_category = category
            
            if best_category:
                categorized[best_category].append({
                    'index': idx,
                    'description': description,
                    'confidence': min(best_score * 2, 1.0)  # Scale confidence
                })
        
        return categorized
    
    def _apply_ml_clustering(self, text_features, descriptions):
        """Apply ML clustering to find additional categories."""
        try:
            # Use TF-IDF vectorization
            vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2
            )
            
            # Only proceed if we have enough data
            if len(text_features) < 5:
                return defaultdict(list)
            
            tfidf_matrix = vectorizer.fit_transform(text_features)
            
            # Determine optimal number of clusters
            n_clusters = min(max(len(text_features) // 10, 3), 15)
            
            # Apply K-means clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(tfidf_matrix)
            
            # Analyze clusters and create categories
            ml_categories = defaultdict(list)
            feature_names = vectorizer.get_feature_names_out()
            
            for cluster_id in range(n_clusters):
                cluster_indices = np.where(cluster_labels == cluster_id)[0]
                
                if len(cluster_indices) < 2:  # Skip small clusters
                    continue
                
                # Get representative terms for this cluster
                cluster_center = kmeans.cluster_centers_[cluster_id]
                top_features_idx = cluster_center.argsort()[-5:][::-1]
                representative_terms = [feature_names[i] for i in top_features_idx]
                
                # Create category name from representative terms
                category_name = f"cluster_{cluster_id}_{representative_terms[0]}"
                
                for idx in cluster_indices:
                    # Calculate confidence based on distance to cluster center
                    point_vector = tfidf_matrix[idx].toarray().flatten()
                    similarity = cosine_similarity([point_vector], [cluster_center])[0][0]
                    confidence = max(similarity, 0.3)  # Minimum confidence
                    
                    ml_categories[category_name].append({
                        'index': idx,
                        'description': descriptions.iloc[idx],
                        'confidence': confidence,
                        'representative_terms': representative_terms[:3]
                    })
            
            return ml_categories
            
        except Exception as e:
            st.warning(f"ML clustering failed: {str(e)}. Using rule-based categorization only.")
            return defaultdict(list)
    
    def _combine_and_rank_categories(self, rule_based, ml_based, descriptions, amounts):
        """Combine rule-based and ML categories and rank by quality."""
        all_categories = {}
        
        # Add rule-based categories (higher priority)
        for category, transactions in rule_based.items():
            if len(transactions) >= 2:  # Only include categories with multiple transactions
                display_name = self.category_display_names.get(category, category.replace('_', ' ').title())
                total_amount = sum(amounts.iloc[t['index']] for t in transactions)
                avg_confidence = np.mean([t['confidence'] for t in transactions])
                
                sample_descriptions = [t['description'] for t in transactions[:3]]
                
                all_categories[display_name] = {
                    'category': display_name,
                    'confidence': avg_confidence,
                    'transaction_count': len(transactions),
                    'total_amount': total_amount,
                    'sample_transactions': '; '.join(sample_descriptions),
                    'source': 'rule_based',
                    'transactions': transactions
                }
        
        # Add ML-based categories for uncategorized transactions
        categorized_indices = set()
        for transactions in rule_based.values():
            categorized_indices.update(t['index'] for t in transactions)
        
        for category, transactions in ml_based.items():
            # Filter out already categorized transactions
            uncategorized_transactions = [
                t for t in transactions if t['index'] not in categorized_indices
            ]
            
            if len(uncategorized_transactions) >= 3:  # Higher threshold for ML categories
                # Create better category name
                if 'representative_terms' in uncategorized_transactions[0]:
                    terms = uncategorized_transactions[0]['representative_terms']
                    category_name = ' & '.join(terms[:2]).title()
                else:
                    category_name = category.replace('_', ' ').title()
                
                total_amount = sum(amounts.iloc[t['index']] for t in uncategorized_transactions)
                avg_confidence = np.mean([t['confidence'] for t in uncategorized_transactions])
                
                sample_descriptions = [t['description'] for t in uncategorized_transactions[:3]]
                
                all_categories[category_name] = {
                    'category': category_name,
                    'confidence': avg_confidence * 0.8,  # Slightly lower confidence for ML
                    'transaction_count': len(uncategorized_transactions),
                    'total_amount': total_amount,
                    'sample_transactions': '; '.join(sample_descriptions),
                    'source': 'ml_based',
                    'transactions': uncategorized_transactions
                }
        
        # Rank categories by confidence and transaction count
        ranked_categories = sorted(
            all_categories.values(),
            key=lambda x: (x['confidence'] * x['transaction_count'], x['total_amount']),
            reverse=True
        )
        
        # Format for display
        recommendations = []
        for cat in ranked_categories[:20]:  # Limit to top 20 categories
            recommendations.append({
                'category': cat['category'],
                'confidence': round(cat['confidence'], 3),
                'transaction_count': cat['transaction_count'],
                'total_amount': round(cat['total_amount'], 2),
                'sample_transactions': cat['sample_transactions'],
                'accepted': True  # Default to accepted
            })
        
        return recommendations
    
    def apply_taxonomy(self, df, accepted_recommendations):
        """Apply accepted taxonomy to the transaction data."""
        try:
            # Create a copy of the dataframe
            categorized_df = df.copy()
            categorized_df['category'] = 'Uncategorized'
            
            # Re-run categorization with accepted categories only
            descriptions = df['description'].fillna('').astype(str)
            
            # Create mapping of transactions to categories
            for recommendation in accepted_recommendations:
                category_name = recommendation['category']
                
                # Find transactions that match this category
                # Re-apply the same logic used in recommendation generation
                for idx, description in enumerate(descriptions):
                    desc_lower = description.lower()
                    
                    # Check if this transaction should belong to this category
                    # Use keywords from the category name and sample transactions
                    category_keywords = self._extract_keywords_from_category(
                        category_name, 
                        recommendation.get('sample_transactions', '')
                    )
                    
                    match_score = 0
                    for keyword in category_keywords:
                        if keyword in desc_lower:
                            match_score += 1
                    
                    # Assign category if there's a good match
                    if match_score > 0 and categorized_df.iloc[idx]['category'] == 'Uncategorized':
                        categorized_df.iloc[idx, categorized_df.columns.get_loc('category')] = category_name
            
            return categorized_df
            
        except Exception as e:
            st.error(f"Error applying taxonomy: {str(e)}")
            return df
    
    def _extract_keywords_from_category(self, category_name, sample_transactions):
        """Extract keywords from category name and sample transactions."""
        keywords = set()
        
        # Add keywords from category name
        category_words = re.findall(r'\w+', category_name.lower())
        keywords.update(word for word in category_words if len(word) > 2)
        
        # Add keywords from sample transactions
        sample_words = re.findall(r'\w+', sample_transactions.lower())
        keywords.update(word for word in sample_words if len(word) > 3)
        
        # Remove common words
        common_words = {'the', 'and', 'for', 'with', 'inc', 'llc', 'corp', 'company', 'service', 'services'}
        keywords = keywords - common_words
        
        return list(keywords)
