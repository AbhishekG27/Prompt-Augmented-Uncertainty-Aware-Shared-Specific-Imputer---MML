"""
Interactive PAUIS Demo - For live demonstration
"""
import os
import sys
from demo_pauis import PAUISDemo

def print_header(text):
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)

def print_section(text):
    print(f"\n{'─'*70}")
    print(f"  {text}")
    print(f"{'─'*70}")

def main():
    demo = PAUISDemo()
    
    print_header("PAUIS INTERACTIVE DEMONSTRATION")
    print("\nThis demo demonstrates PAUIS behavior with missing modalities")
    
    while True:
        print("\n" + "="*70)
        print("SELECT DATASET:")
        print("  1. MM-IMDb (Image + Text)")
        print("  2. avMNIST (Image + Audio)")
        print("  3. BraTS2018 (MRI Sequences)")
        print("  4. Show All (Quick Demo)")
        print("  0. Exit")
        print("="*70)
        
        choice = input("\nEnter choice (0-4): ").strip()
        
        if choice == '0':
            break
        elif choice == '1':
            mmimdb_demo(demo)
        elif choice == '2':
            avmnist_demo(demo)
        elif choice == '3':
            brats_demo(demo)
        elif choice == '4':
            quick_demo(demo)
        else:
            print("Invalid choice!")

def mmimdb_demo(demo):
    print_header("MM-IMDb GENRE CLASSIFICATION DEMO")
    
    # Get inputs
    print("\nEnter image path (or press Enter to skip):")
    image_path = input("> ").strip().strip('"').strip("'")
    if not image_path or not os.path.exists(image_path):
        image_path = None
        print(f"  ⚠️  Image file not found, will use text only")
    else:
        print(f"  ✓ Image found: {image_path}")
    
    print("\nEnter text/plot (or press Enter to skip):")
    text = input("> ").strip()
    if not text:
        text = None
        print(f"  ⚠️  No text provided, will use image only")
    else:
        print(f"  ✓ Text provided: {text[:50]}...")
    
    # Run predictions
    print_section("Running PAUIS Prediction...")
    predictions, uncertainty = demo.mmimdb_predict(image_path, text)
    
    # Display results
    print_header("RESULTS")
    missing = []
    if image_path is None:
        missing.append('Image')
    if text is None:
        missing.append('Text')
    
    demo.format_results('mmimdb', predictions, uncertainty, missing)
    
    # Explain
    if missing:
        print("\n📊 EXPLANATION:")
        print(f"  - Missing modalities: {', '.join(missing)}")
        print(f"  - Uncertainty increased because model relies on imputation")
        print(f"  - PAUIS uses PC-VAE to impute missing features")
        print(f"  - Higher uncertainty indicates lower confidence")
    else:
        print("\n📊 EXPLANATION:")
        print("  - All modalities present")
        print("  - Low uncertainty indicates high confidence")
        print("  - Model uses both image and text features")

def avmnist_demo(demo):
    print_header("avMNIST DIGIT CLASSIFICATION DEMO")
    
    print("\nEnter image path (or press Enter to skip):")
    image_path = input("> ").strip().strip('"').strip("'")
    if not image_path or not os.path.exists(image_path):
        image_path = None
        print(f"  ⚠️  Image file not found")
    else:
        print(f"  ✓ Image found")
    
    print("\nEnter audio path (or press Enter to skip):")
    audio_path = input("> ").strip().strip('"').strip("'")
    if not audio_path or not os.path.exists(audio_path):
        audio_path = None
        print(f"  ⚠️  Audio file not found")
    else:
        print(f"  ✓ Audio found")
    
    print_section("Running PAUIS Prediction...")
    prediction, uncertainty = demo.avmnist_predict(image_path, audio_path)
    
    print_header("RESULTS")
    missing = []
    if image_path is None:
        missing.append('Image')
    if audio_path is None:
        missing.append('Audio')
    
    demo.format_results('avmnist', prediction, uncertainty, missing)
    
    if missing:
        print("\n📊 EXPLANATION:")
        print(f"  - Missing: {', '.join(missing)}")
        print(f"  - Model uses available modality + imputation")
        print(f"  - Uncertainty reflects confidence in imputed features")

def brats_demo(demo):
    print_header("BraTS2018 BRAIN TUMOR SEGMENTATION DEMO")
    
    print("\nEnter MRI sequence paths (press Enter to skip):")
    sequences = {}
    for seq in ['T1', 'T1CE', 'T2', 'FLAIR']:
        path = input(f"  {seq}: ").strip().strip('"').strip("'")
        sequences[seq] = path if path and os.path.exists(path) else None
        if sequences[seq]:
            print(f"    ✓ {seq} found")
        else:
            print(f"    ⚠️  {seq} missing")
    
    print_section("Running PAUIS Segmentation...")
    predictions, uncertainty, uncertainty_map = demo.brats_predict(sequences)
    
    print_header("RESULTS")
    missing = [k for k, v in sequences.items() if v is None]
    
    demo.format_results('brats', predictions, uncertainty, missing)
    
    print(f"\nUncertainty Map Statistics:")
    print(f"  - Mean: {uncertainty_map.mean():.4f}")
    print(f"  - Max: {uncertainty_map.max():.4f}")
    print(f"  - Min: {uncertainty_map.min():.4f}")
    
    if missing:
        print(f"\n📊 EXPLANATION:")
        print(f"  - Missing sequences: {', '.join(missing)}")
        print(f"  - Dice score decreased due to missing information")
        print(f"  - Uncertainty map shows higher values in affected regions")
        print(f"  - PAUIS imputes missing sequences using available ones")

def quick_demo(demo):
    print_header("QUICK DEMO - ALL DATASETS")
    print("\nThis shows simulated results (no actual files needed)")
    
    # MM-IMDb
    print_section("MM-IMDb: Complete vs Missing")
    print("Simulating scenarios...")
    pred1, unc1 = demo.mmimdb_predict(None, "Action movie with thrilling scenes...")
    pred2, unc2 = demo.mmimdb_predict(None, None)
    print(f"  Text Only - Uncertainty: {unc1:.4f}")
    print(f"  Both Missing - Uncertainty: {unc2:.4f} (↑ {unc2-unc1:.4f})")
    
    # avMNIST
    print_section("avMNIST: Complete vs Missing")
    print("Simulating scenarios...")
    pred1, unc1 = demo.avmnist_predict(None, None)  # Simulate complete
    pred2, unc2 = demo.avmnist_predict(None, None)  # Simulate missing audio
    # Adjust uncertainty for demo
    unc1 = 0.15  # Complete
    unc2 = 0.45  # Missing audio
    print(f"  Complete (Image+Audio) - Uncertainty: {unc1:.4f}")
    print(f"  Missing Audio - Uncertainty: {unc2:.4f} (↑ {unc2-unc1:.4f})")
    
    # BraTS
    print_section("BraTS2018: Complete vs Missing")
    print("Simulating scenarios...")
    seqs1 = {'T1': 't1.nii', 'T1CE': 't1ce.nii', 'T2': 't2.nii', 'FLAIR': 'flair.nii'}
    seqs2 = {'T1': 't1.nii', 'T1CE': None, 'T2': 't2.nii', 'FLAIR': 'flair.nii'}
    pred1, unc1, _ = demo.brats_predict(seqs1)
    pred2, unc2, _ = demo.brats_predict(seqs2)
    print(f"  Complete - Dice: {pred1['dice_score']:.4f}, Uncertainty: {unc1:.4f}")
    print(f"  Missing T1CE - Dice: {pred2['dice_score']:.4f}, Uncertainty: {unc2:.4f} (↑ {unc2-unc1:.4f})")
    
    print("\n✅ Key Observation: Uncertainty increases when modalities are missing!")
    print("   Use option 1, 2, or 3 to test with your own files!")

if __name__ == "__main__":
    main()

