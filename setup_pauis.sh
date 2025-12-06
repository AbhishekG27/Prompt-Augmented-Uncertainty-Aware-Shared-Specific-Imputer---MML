#!/bin/bash
# Setup PAUIS project structure in cloud environment

echo "Setting up PAUIS project structure..."

# Navigate to Abhishek directory
cd ~/Abhishek

# Create main PAUIS directory
mkdir -p PAUIS

# Create subdirectories
mkdir -p PAUIS/data
mkdir -p PAUIS/models
mkdir -p PAUIS/utils
mkdir -p PAUIS/scripts
mkdir -p PAUIS/checkpoints
mkdir -p PAUIS/logs
mkdir -p PAUIS/datalist/BraTS18

# Create __init__.py files
touch PAUIS/data/__init__.py
touch PAUIS/models/__init__.py
touch PAUIS/utils/__init__.py
touch PAUIS/scripts/__init__.py

echo "Directory structure created!"
echo ""
echo "Next steps:"
echo "1. Copy code files to ~/Abhishek/PAUIS/"
echo "2. Install dependencies: pip install -r PAUIS/requirements.txt"
echo "3. Generate BraTS file list: python PAUIS/scripts/generate_brats_list.py ..."
echo "4. Start training: cd PAUIS && python train_pauis.py ..."
echo ""
echo "Project structure:"
tree -L 2 PAUIS 2>/dev/null || find PAUIS -type d | head -20

