#!/bin/bash
# Quick start script for PAUIS training

# Set your data root directory
DATA_ROOT="~/Abhishek"

# Choose dataset: mmimdb, avmnist, or brats
DATASET=${1:-mmimdb}

# Training parameters
BATCH_SIZE=16
NUM_EPOCHS=100
LEARNING_RATE=1e-4
MISSING_RATE=0.3
MISSING_PATTERN=MCAR

# Create checkpoint directory
CHECKPOINT_DIR="./checkpoints/${DATASET}"
mkdir -p ${CHECKPOINT_DIR}

echo "=========================================="
echo "Training PAUIS on ${DATASET}"
echo "=========================================="
echo "Data root: ${DATA_ROOT}"
echo "Batch size: ${BATCH_SIZE}"
echo "Epochs: ${NUM_EPOCHS}"
echo "Learning rate: ${LEARNING_RATE}"
echo "Missing rate: ${MISSING_RATE}"
echo "Missing pattern: ${MISSING_PATTERN}"
echo "=========================================="

# Run training
python train_pauis.py \
    --dataset ${DATASET} \
    --data_root ${DATA_ROOT} \
    --batch_size ${BATCH_SIZE} \
    --num_epochs ${NUM_EPOCHS} \
    --learning_rate ${LEARNING_RATE} \
    --missing_rate ${MISSING_RATE} \
    --missing_pattern ${MISSING_PATTERN} \
    --checkpoint_dir ${CHECKPOINT_DIR}

echo "Training completed! Checkpoints saved in ${CHECKPOINT_DIR}"


