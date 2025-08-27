import pandas as pd
import os
from typing import Tuple, Dict, List, Optional


def load_and_merge_dataframes(sections_df_path: str, labels_df_path: str, 
                             merge_on: str = 'donor_prefix') -> pd.DataFrame:
    """
    Load and merge the two dataframes (sections and labels).
    
    Args:
        sections_df_path: Path to CSV with section information
        labels_df_path: Path to CSV with label information  
        merge_on: Column to merge on (usually 'donor_prefix')
    
    Returns:
        Merged dataframe
    """
    print(f"Loading sections dataframe from: {sections_df_path}")
    sections_df = pd.read_csv(sections_df_path)
    print(f"  Shape: {sections_df.shape}")
    print(f"  Columns: {sections_df.columns.tolist()}")
    
    print(f"Loading labels dataframe from: {labels_df_path}")
    labels_df = pd.read_csv(labels_df_path)
    print(f"  Shape: {labels_df.shape}")
    print(f"  Columns: {labels_df.columns.tolist()}")
    
    # Check if merge column exists in both
    if merge_on not in sections_df.columns:
        raise ValueError(f"Merge column '{merge_on}' not found in sections dataframe")
    if merge_on not in labels_df.columns:
        raise ValueError(f"Merge column '{merge_on}' not found in labels dataframe")
    
    # Show unique values in merge column
    sections_donors = set(sections_df[merge_on].unique())
    labels_donors = set(labels_df[merge_on].unique())
    
    print(f"\nDonors in sections df: {len(sections_donors)}")
    print(f"Donors in labels df: {len(labels_donors)}")
    print(f"Common donors: {len(sections_donors & labels_donors)}")
    print(f"Only in sections: {len(sections_donors - labels_donors)}")
    print(f"Only in labels: {len(labels_donors - sections_donors)}")
    
    # Merge dataframes
    print(f"\nMerging dataframes on '{merge_on}'...")
    merged_df = pd.merge(sections_df, labels_df, on=merge_on, how='inner')
    
    print(f"Merged dataframe shape: {merged_df.shape}")
    print(f"Merged dataframe columns: {merged_df.columns.tolist()}")
    
    return merged_df


def validate_dataframes(sections_df_path: str, labels_df_path: str, 
                       required_sections_cols: List[str] = None,
                       required_labels_cols: List[str] = None) -> Dict:
    """
    Validate the structure of both dataframes before processing.
    
    Args:
        sections_df_path: Path to sections CSV
        labels_df_path: Path to labels CSV
        required_sections_cols: Required columns for sections df
        required_labels_cols: Required columns for labels df
    
    Returns:
        Dictionary with validation results
    """
    if required_sections_cols is None:
        required_sections_cols = ['donor_prefix', 'section_data_set_id']
    
    if required_labels_cols is None:
        required_labels_cols = ['donor_prefix']
    
    validation_results = {
        'sections_df': {'valid': True, 'issues': []},
        'labels_df': {'valid': True, 'issues': []},
        'compatibility': {'valid': True, 'issues': []}
    }
    
    try:
        # Check sections dataframe
        sections_df = pd.read_csv(sections_df_path)
        
        # Check required columns
        missing_sections_cols = [col for col in required_sections_cols if col not in sections_df.columns]
        if missing_sections_cols:
            validation_results['sections_df']['valid'] = False
            validation_results['sections_df']['issues'].append(f"Missing columns: {missing_sections_cols}")
        
        # Check for duplicates
        if sections_df.duplicated().any():
            validation_results['sections_df']['issues'].append("Contains duplicate rows")
        
        # Check for null values in required columns
        for col in required_sections_cols:
            if col in sections_df.columns and sections_df[col].isnull().any():
                validation_results['sections_df']['issues'].append(f"Null values in column: {col}")
        
    except Exception as e:
        validation_results['sections_df']['valid'] = False
        validation_results['sections_df']['issues'].append(f"Error loading file: {str(e)}")
    
    try:
        # Check labels dataframe
        labels_df = pd.read_csv(labels_df_path)
        
        # Check required columns
        missing_labels_cols = [col for col in required_labels_cols if col not in labels_df.columns]
        if missing_labels_cols:
            validation_results['labels_df']['valid'] = False
            validation_results['labels_df']['issues'].append(f"Missing columns: {missing_labels_cols}")
        
        # Check for null values in required columns
        for col in required_labels_cols:
            if col in labels_df.columns and labels_df[col].isnull().any():
                validation_results['labels_df']['issues'].append(f"Null values in column: {col}")
        
    except Exception as e:
        validation_results['labels_df']['valid'] = False
        validation_results['labels_df']['issues'].append(f"Error loading file: {str(e)}")
    
    # Check compatibility between dataframes
    if validation_results['sections_df']['valid'] and validation_results['labels_df']['valid']:
        try:
            sections_donors = set(sections_df['donor_prefix'].unique())
            labels_donors = set(labels_df['donor_prefix'].unique())
            
            common_donors = sections_donors & labels_donors
            if len(common_donors) == 0:
                validation_results['compatibility']['valid'] = False
                validation_results['compatibility']['issues'].append("No common donors between dataframes")
            elif len(common_donors) < max(len(sections_donors), len(labels_donors)) * 0.5:
                validation_results['compatibility']['issues'].append(f"Low overlap: only {len(common_donors)} common donors")
            
        except Exception as e:
            validation_results['compatibility']['valid'] = False
            validation_results['compatibility']['issues'].append(f"Error checking compatibility: {str(e)}")
    
    return validation_results


def inspect_dataframe_structure(df_path: str, df_name: str = ""):
    """
    Print detailed information about a dataframe structure.
    
    Args:
        df_path: Path to CSV file
        df_name: Name for the dataframe (for display)
    """
    try:
        df = pd.read_csv(df_path)
        
        print(f"\n=== {df_name.upper()} DATAFRAME INSPECTION ===")
        print(f"File: {df_path}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        print("\nColumn details:")
        for col in df.columns:
            non_null_count = df[col].count()
            null_count = df[col].isnull().sum()
            unique_count = df[col].nunique()
            dtype = df[col].dtype
            
            print(f"  {col}:")
            print(f"    Type: {dtype}")
            print(f"    Non-null: {non_null_count}/{len(df)} ({non_null_count/len(df)*100:.1f}%)")
            print(f"    Unique values: {unique_count}")
            
            # Show sample values
            if unique_count <= 10:
                print(f"    Values: {sorted(df[col].dropna().unique().tolist())}")
            else:
                print(f"    Sample values: {df[col].dropna().head(5).tolist()}")
        
        print(f"\nFirst few rows:")
        print(df.head())
        
        if 'donor_prefix' in df.columns:
            print(f"\nDonor information:")
            donors = df['donor_prefix'].unique()
            print(f"  Unique donors: {len(donors)}")
            print(f"  Sample donors: {donors[:10]}")
            if len(donors) > 10:
                print(f"  ... and {len(donors)-10} more")
        
    except Exception as e:
        print(f"Error inspecting {df_name} dataframe: {e}")


def get_label_columns(labels_df_path: str, exclude_cols: List[str] = None) -> List[str]:
    """
    Automatically detect label columns in the labels dataframe.
    
    Args:
        labels_df_path: Path to labels CSV
        exclude_cols: Columns to exclude from being considered as labels
    
    Returns:
        List of potential label column names
    """
    if exclude_cols is None:
        exclude_cols = ['donor_prefix', 'donor_id', 'subject_id', 'index', 'id']
    
    try:
        df = pd.read_csv(labels_df_path)
        
        # Get all columns except excluded ones
        potential_label_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Filter for columns that look like labels (numeric, binary, or categorical)
        label_cols = []
        for col in potential_label_cols:
            dtype = df[col].dtype
            unique_vals = df[col].nunique()
            
            # Consider as label if:
            # 1. Numeric with reasonable number of unique values
            # 2. Binary (0/1, True/False)
            # 3. Categorical with limited categories
            if (dtype in ['int64', 'float64'] and unique_vals <= 10) or \
               (unique_vals == 2) or \
               (dtype == 'object' and unique_vals <= 20):
                label_cols.append(col)
        
        print(f"Detected potential label columns: {label_cols}")
        return label_cols
        
    except Exception as e:
        print(f"Error detecting label columns: {e}")
        return []


def create_merged_dataset_info(merged_df: pd.DataFrame) -> Dict:
    """
    Create summary information about the merged dataset.
    
    Args:
        merged_df: The merged dataframe
    
    Returns:
        Dictionary with dataset information
    """
    info = {
        'total_samples': len(merged_df),
        'unique_donors': merged_df['donor_prefix'].nunique(),
        'sections_per_donor': {},
        'donor_list': sorted(merged_df['donor_prefix'].unique().tolist())
    }
    
    # Calculate sections per donor
    sections_per_donor = merged_df.groupby('donor_prefix')['section_data_set_id'].nunique()
    info['sections_per_donor'] = sections_per_donor.to_dict()
    info['avg_sections_per_donor'] = sections_per_donor.mean()
    info['max_sections_per_donor'] = sections_per_donor.max()
    info['min_sections_per_donor'] = sections_per_donor.min()
    
    # Detect label columns (excluding merge and id columns)
    exclude_cols = ['donor_prefix', 'section_data_set_id', 'section_number', 'plane_of_section']
    potential_labels = [col for col in merged_df.columns if col not in exclude_cols]
    info['potential_label_columns'] = potential_labels
    
    return info