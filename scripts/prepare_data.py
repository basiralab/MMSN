import os
import sys
import torch
import pandas as pd
import argparse
import yaml

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.histo_dataset import create_histology_dataset_from_dataframe
from src.data import MRIDataset
from src.data.dataframe_utils import (
    load_and_merge_dataframes, 
    validate_dataframes, 
    inspect_dataframe_structure,
    get_label_columns,
    create_merged_dataset_info
)


def prepare_reference_colors():
    """Prepare your specific reference colors"""
    return {
        'white':   [255, 255, 255],
        'black':   [0, 0, 0],
        'red':     [255, 0, 0],
        'orange':  [240, 108, 35],
        'purple':  [128, 0, 128],
        'lightblue': [87, 202, 244],
        'darkblue':  [0, 0, 139],
        'green':   [95, 205, 61],
        'teal':    [95, 205, 173],
        'cyan':    [70, 142, 164]
    }


def create_datasets_from_two_dataframes(config_path, mri_data_path, mask_data_path, 
                                      sections_df_path, labels_df_path, output_dir):
    """
    Create both MRI and Histology datasets from two separate dataframes.
    
    Args:
        config_path: Path to configuration file
        mri_data_path: Path to MRI data
        mask_data_path: Path to mask data
        sections_df_path: Path to sections dataframe CSV
        labels_df_path: Path to labels dataframe CSV
        output_dir: Output directory for caches and logs
    
    Returns:
        mri_dataset, histo_dataset, merged_df
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directories
    mri_cache_dir = os.path.join(output_dir, 'cache', 'mri')
    histo_cache_dir = os.path.join(output_dir, 'cache', 'histo')
    os.makedirs(mri_cache_dir, exist_ok=True)
    os.makedirs(histo_cache_dir, exist_ok=True)
    
    print("="*60)
    print("STEP 1: VALIDATING DATAFRAMES")
    print("="*60)
    
    # Validate dataframes
    validation = validate_dataframes(sections_df_path, labels_df_path)
    
    for df_name, results in validation.items():
        print(f"\n{df_name.upper()}:")
        if results['valid']:
            print("  ✅ Valid")
        else:
            print("  ❌ Issues found")
        
        for issue in results['issues']:
            print(f"  - {issue}")
    
    if not all(v['valid'] for v in validation.values()):
        print("\n⚠️  Validation issues found. Proceeding anyway...")
    
    print("\n" + "="*60)
    print("STEP 2: LOADING AND MERGING DATAFRAMES")
    print("="*60)
    
    # Load and merge dataframes
    merged_df = load_and_merge_dataframes(sections_df_path, labels_df_path, merge_on='donor_prefix')
    
    # Create dataset info
    dataset_info = create_merged_dataset_info(merged_df)
    
    print(f"\n📊 DATASET SUMMARY:")
    print(f"  Total samples: {dataset_info['total_samples']}")
    print(f"  Unique donors: {dataset_info['unique_donors']}")
    print(f"  Avg sections per donor: {dataset_info['avg_sections_per_donor']:.1f}")
    print(f"  Potential label columns: {dataset_info['potential_label_columns']}")
    
    # Save merged dataframe for reference
    merged_df_path = os.path.join(output_dir, 'merged_dataframe.csv')
    merged_df.to_csv(merged_df_path, index=False)
    print(f"  💾 Saved merged dataframe: {merged_df_path}")
    
    print("\n" + "="*60)
    print("STEP 3: CREATING MRI DATASET")
    print("="*60)
    
    mri_dataset = MRIDataset(
        mri_root_dir=mri_data_path,
        mask_root_dir=mask_data_path,
        max_blocks_per_graph=config['data']['mri']['max_blocks_per_graph'],
        use_cache_MRI=config['data']['mri']['use_cache'],
        cache_dir=mri_cache_dir,
        block_size=config['data']['mri']['block_size']
    )
    
    print("\n" + "="*60)
    print("STEP 4: CREATING HISTOLOGY DATASET")
    print("="*60)
    
    # Create histology dataset with your reference colors
    reference_colors = prepare_reference_colors()
    histology_config_path = config.get('histology_config_path', 'configs/histology_config.yaml')
    
    histo_dataset = create_histology_dataset_from_dataframe(
        df=merged_df,
        reference_colors=reference_colors,
        cache_dir=histo_cache_dir,
        config_path=histology_config_path
    )
    
    print(f"\n✅ DATASETS CREATED SUCCESSFULLY!")
    print(f"   MRI: {len(mri_dataset)} samples")
    print(f"   Histology: {len(histo_dataset)} samples")
    
    return mri_dataset, histo_dataset, merged_df


def main():
    parser = argparse.ArgumentParser(description='Prepare MMSN datasets from two dataframes')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--mri_data_path', type=str, required=True,
                       help='Path to MRI data directory')
    parser.add_argument('--mask_data_path', type=str, required=True,
                       help='Path to mask data directory')
    parser.add_argument('--sections_df_path', type=str, required=True,
                       help='Path to sections dataframe CSV (contains section_data_set_id)')
    parser.add_argument('--labels_df_path', type=str, required=True,
                       help='Path to labels dataframe CSV (contains labels for each donor)')
    parser.add_argument('--output_dir', type=str, default='./data_prep_output',
                       help='Output directory for caches and logs')
    parser.add_argument('--inspect_only', action='store_true',
                       help='Only inspect dataframes without creating datasets')
    parser.add_argument('--validate_only', action='store_true',
                       help='Only validate dataframes structure')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.inspect_only:
        print("=== INSPECTION MODE ===")
        inspect_dataframe_structure(args.sections_df_path, "SECTIONS")
        inspect_dataframe_structure(args.labels_df_path, "LABELS")
        
        print("\n=== ATTEMPTING MERGE ===")
        try:
            merged_df = load_and_merge_dataframes(args.sections_df_path, args.labels_df_path)
            dataset_info = create_merged_dataset_info(merged_df)
            
            print(f"\n📊 MERGED DATASET INFO:")
            for key, value in dataset_info.items():
                if key == 'sections_per_donor':
                    print(f"  {key}: {dict(list(value.items())[:5])}{'...' if len(value) > 5 else ''}")
                else:
                    print(f"  {key}: {value}")
                    
        except Exception as e:
            print(f"❌ Error merging dataframes: {e}")
        
        return
    
    if args.validate_only:
        print("=== VALIDATION MODE ===")
        validation = validate_dataframes(args.sections_df_path, args.labels_df_path)
        
        for df_name, results in validation.items():
            print(f"\n{df_name.replace('_', ' ').title()}:")
            if results['valid']:
                print("  ✅ Valid")
            else:
                print("  ❌ Issues found:")
                for issue in results['issues']:
                    print(f"    - {issue}")
        
        return
    
    # Create datasets
    print("=== FULL DATASET CREATION ===")
    mri_dataset, histo_dataset, merged_df = create_datasets_from_two_dataframes(
        config_path=args.config,
        mri_data_path=args.mri_data_path,
        mask_data_path=args.mask_data_path,
        sections_df_path=args.sections_df_path,
        labels_df_path=args.labels_df_path,
        output_dir=args.output_dir
    )
    
    print("\n" + "="*60)
    print("STEP 5: TESTING SAMPLE LOADING")
    print("="*60)
    
    # Test loading one sample from each dataset
    try:
        print("Testing MRI sample loading...")
        mri_sample = mri_dataset[0]
        print(f"✅ MRI sample loaded successfully!")
        print(f"   Nodes: {mri_sample.x.shape[0]}, Features: {mri_sample.x.shape[1]}")
        print(f"   Edges: {mri_sample.edge_index.shape[1]}")
        print(f"   Donor ID: {mri_sample.donor_id}")
    except Exception as e:
        print(f"❌ Error loading MRI sample: {e}")
    
    try:
        print("Testing Histology sample loading...")
        histo_sample = histo_dataset[0]
        histo_graphs = histo_sample['histology_graphs']
        print(f"✅ Histology sample loaded successfully!")
        print(f"   Donor ID: {histo_sample['donor_id']}")
        print(f"   Number of graphs: {len(histo_graphs)}")
        if histo_graphs:
            graph = histo_graphs[0]
            print(f"   First graph - Nodes: {graph.x.shape[0]}, Features: {graph.x.shape[1]}")
            print(f"   First graph - Edges: {graph.edge_index.shape[1]}")
            print(f"   Unique labels: {torch.unique(graph.y).tolist()}")
    except Exception as e:
        print(f"❌ Error loading histology sample: {e}")
    
    print("\n🎉 DATA PREPARATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()