"""
Generate file list for BraTS2018 dataset
"""
import os
import argparse
import csv

def generate_brats_list(data_root, output_path, split='train'):
    """
    Generate CSV file list for BraTS dataset
    
    Args:
        data_root: Root directory containing BraTS data
        output_path: Path to save CSV file
        split: 'train' or 'val'
    """
    # Find all patient directories
    patient_dirs = []
    for item in os.listdir(data_root):
        item_path = os.path.join(data_root, item)
        if os.path.isdir(item_path):
            # Check if it has required files
            required_files = ['_flair.nii', '_t1.nii', '_t1ce.nii', '_t2.nii', '_seg.nii']
            has_all = True
            for suffix in required_files:
                files = [f for f in os.listdir(item_path) if f.endswith(suffix)]
                if len(files) == 0:
                    has_all = False
                    break
            
            if has_all:
                patient_dirs.append(item)
    
    # Write to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['BraTS_2020_subject_ID'])  # Header
        
        for patient_dir in sorted(patient_dirs):
            writer.writerow([patient_dir])
    
    print(f"Generated list with {len(patient_dirs)} patients")
    print(f"Saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate BraTS file list')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Root directory containing BraTS data')
    parser.add_argument('--output', type=str, required=True,
                       help='Output CSV file path')
    parser.add_argument('--split', type=str, default='train',
                       choices=['train', 'val'],
                       help='Split type')
    
    args = parser.parse_args()
    generate_brats_list(args.data_root, args.output, args.split)


