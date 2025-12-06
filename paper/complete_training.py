"""
Complete AU Recognition System for DISFA Dataset
Combines landmark-based features and 64×64 grayscale image intensity features
Uses ID3, Random Forest, and SVM with hyperparameter tuning
Includes PCA dimensionality reduction and visualizations
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from PIL import Image
from tqdm import tqdm
import os
import pickle
import math
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
import joblib
import warnings
warnings.filterwarnings('ignore')


# ==================== GPU CHECK ====================

def check_gpu():
    """Check CUDA availability and GPU information"""
    if torch.cuda.is_available():
        print(f"✓ CUDA is available!")
        print(f"  GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA Version: {torch.version.cuda}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return True
    else:
        print("✗ CUDA is not available. Using CPU.")
        return False


# ==================== LANDMARK FEATURE EXTRACTION ====================

def load_landmarks(landmark_file):
    """Load facial landmarks from file"""
    landmarks = []
    if os.path.exists(landmark_file):
        try:
            with open(landmark_file, 'r') as f:
                for line in f.readlines():
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            x, y = float(parts[0]), float(parts[1])
                            landmarks.append([x, y])
                        except ValueError:
                            continue
        except Exception as e:
            pass
    return np.array(landmarks) if len(landmarks) > 0 else None


def normalize_landmarks(landmarks):
    """Normalize landmarks to [0, 1] range"""
    if landmarks is None or len(landmarks) == 0:
        return None
    landmarks = np.array(landmarks)
    min_vals = landmarks.min(axis=0)
    max_vals = landmarks.max(axis=0)
    # Avoid division by zero
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1
    normalized = (landmarks - min_vals) / range_vals
    return normalized


def get_regional_statistics(landmarks):
    """Extract regional statistics for eyes, mouth, nose, and jaw"""
    if landmarks is None or len(landmarks) < 10:
        # Return zeros if landmarks are missing
        return np.zeros(20)  # 5 stats * 4 regions
    
    landmarks = np.array(landmarks)
    n_points = len(landmarks)
    
    # Define regions (approximate indices - adjust based on your landmark format)
    # Assuming 68-point format or similar
    if n_points >= 68:
        # 68-point format
        left_eye_indices = list(range(36, 42))
        right_eye_indices = list(range(42, 48))
        nose_indices = list(range(27, 36))
        mouth_indices = list(range(48, 68))
        jaw_indices = list(range(0, 17))
    elif n_points >= 49:
        # 49-point format
        left_eye_indices = list(range(19, 25))
        right_eye_indices = list(range(25, 31))
        nose_indices = list(range(13, 19))
        mouth_indices = list(range(31, 49))
        jaw_indices = list(range(0, 13))
    else:
        # Fallback: divide into 4 regions
        quarter = n_points // 4
        left_eye_indices = list(range(0, quarter))
        right_eye_indices = list(range(quarter, 2*quarter))
        nose_indices = list(range(2*quarter, 3*quarter))
        mouth_indices = list(range(3*quarter, n_points))
        jaw_indices = list(range(0, n_points))
    
    def get_stats(region_points):
        if len(region_points) == 0:
            return [0, 0, 0, 0, 0]
        region = landmarks[region_points]
        return [
            np.mean(region[:, 0]),  # Mean X
            np.mean(region[:, 1]),  # Mean Y
            np.std(region[:, 0]),   # Std X
            np.std(region[:, 1]),   # Std Y
            np.mean(np.sqrt(region[:, 0]**2 + region[:, 1]**2))  # Mean distance from origin
        ]
    
    stats = []
    stats.extend(get_stats(left_eye_indices))
    stats.extend(get_stats(right_eye_indices))
    stats.extend(get_stats(nose_indices))
    stats.extend(get_stats(mouth_indices))
    
    return np.array(stats)


def get_geometric_features(landmarks):
    """Extract geometric distances and angles"""
    if landmarks is None or len(landmarks) < 3:
        return np.zeros(50)  # Return zeros if insufficient landmarks
    
    landmarks = np.array(landmarks)
    n_points = len(landmarks)
    
    features = []
    
    # Distances between key points
    # Eye width, eye height, mouth width, mouth height, etc.
    if n_points >= 10:
        # Distance features
        key_pairs = [
            (0, n_points//4),      # Left to right
            (n_points//4, n_points//2),  # Right to center
            (n_points//2, 3*n_points//4),  # Center to left
            (0, n_points//2),       # Diagonal
            (n_points//4, 3*n_points//4),  # Diagonal
        ]
        
        for i, j in key_pairs[:min(10, len(key_pairs))]:
            if i < n_points and j < n_points:
                dist = np.linalg.norm(landmarks[i] - landmarks[j])
                features.append(dist)
        
        # Angle features
        if n_points >= 3:
            for i in range(min(10, n_points-2)):
                p1, p2, p3 = landmarks[i], landmarks[i+1], landmarks[i+2]
                v1 = p2 - p1
                v2 = p3 - p2
                if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle = np.arccos(cos_angle)
                    features.append(angle)
    
    # Pad or truncate to fixed size
    target_size = 50
    if len(features) < target_size:
        features.extend([0] * (target_size - len(features)))
    else:
        features = features[:target_size]
    
    return np.array(features)


def extract_landmark_features(landmarks_dir, subject, expression, frame_num):
    """Extract all landmark-based features"""
    # Try different possible landmark file paths
    possible_paths = [
        os.path.join(landmarks_dir, subject, subject, expression, f'{frame_num:03d}.txt'),
        os.path.join(landmarks_dir, subject, expression, f'{frame_num:03d}.txt'),
        os.path.join(landmarks_dir, subject, f'{frame_num:03d}.txt'),
    ]
    
    landmarks = None
    for path in possible_paths:
        if os.path.exists(path):
            landmarks = load_landmarks(path)
            if landmarks is not None:
                break
    
    if landmarks is None:
        # Return zero features if landmarks not found
        normalized_coords = np.zeros(136)  # 68 points * 2 coordinates
        regional_stats = np.zeros(20)
        geometric_features = np.zeros(50)
    else:
        # Normalize landmarks
        normalized_landmarks = normalize_landmarks(landmarks)
        if normalized_landmarks is not None:
            normalized_coords = normalized_landmarks.flatten()
        else:
            normalized_coords = np.zeros(136)
        
        # Regional statistics
        regional_stats = get_regional_statistics(landmarks)
        
        # Geometric features
        geometric_features = get_geometric_features(landmarks)
    
    # Combine all landmark features
    landmark_features = np.concatenate([
        normalized_coords,
        regional_stats,
        geometric_features
    ])
    
    return landmark_features


# ==================== IMAGE INTENSITY FEATURES ====================

def extract_image_intensity_features(image_path, target_size=64):
    """Extract 64×64 grayscale image intensity features"""
    try:
        image = Image.open(image_path).convert('RGB')
        # Convert to grayscale
        image = image.convert('L')
        # Resize to target size
        image = image.resize((target_size, target_size), Image.Resampling.LANCZOS)
        # Convert to numpy array and normalize to [0, 1]
        img_array = np.array(image, dtype=np.float32) / 255.0
        # Flatten to feature vector
        features = img_array.flatten()
        return features
    except Exception as e:
        # Return zeros if image loading fails
        return np.zeros(target_size * target_size)


# ==================== DATASET DEFINITIONS ====================

class DISFADataset(Dataset):
    """DISFA+ Dataset Loader with landmark and image feature extraction"""
    def __init__(self, images_dir, labels_dir, landmarks_dir, subjects, transform=None, debug=False):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.landmarks_dir = landmarks_dir
        self.subjects = subjects
        self.transform = transform
        self.debug = debug
        self.au_list = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
        self.samples = []
        self._build_dataset()
        
    def _build_dataset(self):
        print(f"Building dataset from: {self.images_dir}")
        print(f"Subjects: {self.subjects}")
        
        total_samples = 0
        for subject in self.subjects:
            # Try different possible paths
            possible_paths = [
                os.path.join(self.images_dir, subject, subject),
                os.path.join(self.images_dir, subject),
            ]
            
            subject_images_dir = None
            for path in possible_paths:
                if os.path.exists(path):
                    subject_images_dir = path
                    if self.debug:
                        print(f"Found images directory for {subject}: {path}")
                    break
            
            if subject_images_dir is None:
                if self.debug:
                    print(f"Warning: Images directory not found for {subject}")
                continue
            
            # Try different possible label directory structures
            possible_label_dirs = [
                os.path.join(self.labels_dir, subject),
                os.path.join(self.labels_dir, subject, subject),
            ]
            
            subject_labels_dir = None
            for label_dir in possible_label_dirs:
                if os.path.exists(label_dir):
                    contents = os.listdir(label_dir)
                    if any(os.path.isdir(os.path.join(label_dir, d)) for d in contents):
                        subject_labels_dir = label_dir
                        break
                    elif any(f.endswith('.txt') for f in contents):
                        subject_labels_dir = label_dir
                        break
            
            if subject_labels_dir is None:
                continue
            
            # Get all expression directories
            try:
                expressions = [d for d in os.listdir(subject_images_dir) 
                              if os.path.isdir(os.path.join(subject_images_dir, d))]
            except Exception as e:
                continue
            
            # Get available label expressions
            import glob
            txt_files = glob.glob(os.path.join(self.labels_dir, subject, '**', '*.txt'), recursive=True)
            label_expr_map = {}
            
            if len(txt_files) > 0:
                for txt_file in txt_files:
                    expr_dir = os.path.dirname(txt_file)
                    expr_name = os.path.basename(expr_dir)
                    rel_path = os.path.relpath(expr_dir, os.path.join(self.labels_dir, subject))
                    if rel_path.startswith(subject + os.sep):
                        rel_path = rel_path[len(subject) + 1:]
                    if rel_path and rel_path != expr_name:
                        expr_name = rel_path.replace(os.sep, '_') if os.sep in rel_path else rel_path
                    if expr_name not in label_expr_map:
                        label_expr_map[expr_name] = expr_dir
            
            for expression in expressions:
                expr_images_dir = os.path.join(subject_images_dir, expression)
                expr_labels_dir = label_expr_map.get(expression, None)
                
                if expr_labels_dir is None:
                    continue
                
                # Get all image files
                try:
                    image_files = sorted([f for f in os.listdir(expr_images_dir) 
                                        if f.endswith(('.jpg', '.JPG', '.jpeg', '.JPEG'))])
                except Exception:
                    continue
                
                if len(image_files) == 0:
                    continue
                
                # Load labels
                labels = {}
                for au in self.au_list:
                    label_file = os.path.join(expr_labels_dir, f'{au}.txt')
                    if os.path.exists(label_file):
                        try:
                            with open(label_file, 'r') as f:
                                au_labels = []
                                for line in f.readlines():
                                    line = line.strip()
                                    if not line or line.startswith('#'):
                                        continue
                                    parts = line.split()
                                    if len(parts) >= 2:
                                        try:
                                            intensity = int(parts[-1])
                                            au_labels.append(intensity)
                                        except ValueError:
                                            continue
                                labels[au] = au_labels
                        except Exception:
                            labels[au] = []
                    else:
                        labels[au] = []
                
                if len(labels.get(self.au_list[0], [])) == 0:
                    continue
                
                # Create samples
                max_frames = min(len(image_files), len(labels.get(self.au_list[0], [])))
                for i, img_file in enumerate(image_files[:max_frames]):
                    try:
                        frame_num = int(os.path.splitext(img_file)[0])
                    except:
                        frame_num = i
                    
                    if frame_num < len(labels.get(self.au_list[0], [])):
                        self.samples.append({
                            'subject': subject,
                            'expression': expression,
                            'image_path': os.path.join(expr_images_dir, img_file),
                            'frame_num': frame_num,
                            'labels': {au: labels[au][frame_num] if au in labels and frame_num < len(labels[au]) else 0 
                                      for au in self.au_list}
                        })
                        total_samples += 1
        
        print(f"Total samples loaded: {len(self.samples)}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Extract landmark features
        landmark_features = extract_landmark_features(
            self.landmarks_dir,
            sample['subject'],
            sample['expression'],
            sample['frame_num']
        )
        
        # Extract image intensity features
        image_features = extract_image_intensity_features(sample['image_path'], target_size=64)
        
        # Combine features
        combined_features = np.concatenate([landmark_features, image_features])
        
        labels = np.array([sample['labels'][au] for au in self.au_list], dtype=np.int64)
        
        return combined_features, labels, sample['subject'], sample['expression'], sample['frame_num']


def get_data_loaders(images_dir, labels_dir, landmarks_dir, 
                     train_subjects, val_subjects, 
                     batch_size=32, num_workers=4, debug=True):
    print(f"\nChecking directories...")
    print(f"Images dir exists: {os.path.exists(images_dir)}")
    print(f"Labels dir exists: {os.path.exists(labels_dir)}")
    print(f"Landmarks dir exists: {os.path.exists(landmarks_dir)}")
    
    print("\nBuilding training dataset...")
    train_dataset = DISFADataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        landmarks_dir=landmarks_dir,
        subjects=train_subjects,
        transform=None,
        debug=debug
    )
    
    print("\nBuilding validation dataset...")
    val_dataset = DISFADataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        landmarks_dir=landmarks_dir,
        subjects=val_subjects,
        transform=None,
        debug=debug
    )
    
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty!")
    if len(val_dataset) == 0:
        raise ValueError("Validation dataset is empty!")
    
    if len(train_dataset) < 100:
        num_workers = 0
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader


# ==================== FEATURE EXTRACTION AND PCA ====================

def extract_all_features(data_loader):
    """Extract all features from data loader"""
    all_features = []
    all_labels = []
    
    pbar = tqdm(data_loader, desc='Extracting features')
    for features, labels, _, _, _ in pbar:
        all_features.append(features.numpy())
        all_labels.append(labels.numpy())
    
    all_features = np.vstack(all_features)
    all_labels = np.vstack(all_labels)
    
    return all_features, all_labels


def apply_pca(X_train, X_val, variance_threshold=0.95):
    """Apply PCA to retain at least 95% variance"""
    print(f"\nApplying PCA to retain {variance_threshold*100:.1f}% variance...")
    print(f"Original feature dimension: {X_train.shape[1]}")
    
    pca = PCA(n_components=variance_threshold)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    
    n_components = pca.n_components_
    explained_variance = pca.explained_variance_ratio_.sum()
    
    print(f"Reduced feature dimension: {n_components}")
    print(f"Explained variance: {explained_variance:.4f} ({explained_variance*100:.2f}%)")
    
    return X_train_pca, X_val_pca, pca


# ==================== ML MODEL TRAINING ====================

def train_ml_models(X_train, y_train, X_val, y_val, save_dir='./checkpoints'):
    """Train ID3, Random Forest, and SVM with hyperparameter tuning"""
    os.makedirs(save_dir, exist_ok=True)
    
    num_aus = y_train.shape[1]
    au_names = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
    
    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    joblib.dump(scaler, os.path.join(save_dir, 'scaler.pkl'))
    
    results = {
        'id3': {'models': [], 'metrics': []},
        'rf': {'models': [], 'metrics': []},
        'svm': {'models': [], 'metrics': []}
    }
    
    # Hyperparameter grids for GridSearchCV
    rf_param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, 30],
        'min_samples_split': [2, 5, 10]
    }
    
    svm_param_grid = {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto', 0.001, 0.01],
        'kernel': ['rbf', 'linear']
    }
    
    for model_name in ['id3', 'rf', 'svm']:
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()} models for each AU")
        print(f"{'='*60}")
        
        au_models = []
        all_metrics = []
        
        for au_idx in range(num_aus):
            au_name = au_names[au_idx]
            print(f"\nTraining {model_name.upper()} for {au_name}...")
            
            y_train_au = y_train[:, au_idx]
            y_val_au = y_val[:, au_idx]
            
            # Create and train model
            if model_name == 'id3':
                model = DecisionTreeClassifier(
                    criterion='entropy',  # ID3 uses entropy
                    max_depth=20,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42
                )
                model.fit(X_train_scaled, y_train_au)
                
            elif model_name == 'rf':
                base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
                grid_search = GridSearchCV(
                    base_model,
                    rf_param_grid,
                    cv=3,
                    scoring='accuracy',
                    n_jobs=-1,
                    verbose=0
                )
                grid_search.fit(X_train_scaled, y_train_au)
                model = grid_search.best_estimator_
                print(f"  Best params: {grid_search.best_params_}")
                
            elif model_name == 'svm':
                base_model = SVC(random_state=42, probability=True)
                grid_search = GridSearchCV(
                    base_model,
                    svm_param_grid,
                    cv=3,
                    scoring='accuracy',
                    n_jobs=-1,
                    verbose=0
                )
                grid_search.fit(X_train_scaled, y_train_au)
                model = grid_search.best_estimator_
                print(f"  Best params: {grid_search.best_params_}")
            
            # Evaluate
            train_pred = model.predict(X_train_scaled)
            val_pred = model.predict(X_val_scaled)
            
            # Calculate metrics
            train_metrics = {
                'accuracy': accuracy_score(y_train_au, train_pred),
                'precision': precision_score(y_train_au, train_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_train_au, train_pred, average='weighted', zero_division=0),
                'f1': f1_score(y_train_au, train_pred, average='weighted', zero_division=0)
            }
            
            val_metrics = {
                'accuracy': accuracy_score(y_val_au, val_pred),
                'precision': precision_score(y_val_au, val_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_val_au, val_pred, average='weighted', zero_division=0),
                'f1': f1_score(y_val_au, val_pred, average='weighted', zero_division=0)
            }
            
            metrics = {'train': train_metrics, 'val': val_metrics}
            all_metrics.append(metrics)
            au_models.append(model)
            
            print(f"  Train - Acc: {train_metrics['accuracy']:.4f}, Prec: {train_metrics['precision']:.4f}, "
                  f"Rec: {train_metrics['recall']:.4f}, F1: {train_metrics['f1']:.4f}")
            print(f"  Val   - Acc: {val_metrics['accuracy']:.4f}, Prec: {val_metrics['precision']:.4f}, "
                  f"Rec: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}")
            
            # Save individual model
            model_path = os.path.join(save_dir, f'{model_name}_{au_name}.pkl')
            joblib.dump(model, model_path)
        
        results[model_name]['models'] = au_models
        results[model_name]['metrics'] = all_metrics
        
        # Print summary
        avg_val_acc = np.mean([m['val']['accuracy'] for m in all_metrics])
        avg_val_f1 = np.mean([m['val']['f1'] for m in all_metrics])
        print(f"\n{model_name.upper()} Summary:")
        print(f"  Average Val Accuracy: {avg_val_acc:.4f}")
        print(f"  Average Val F1-Score: {avg_val_f1:.4f}")
    
    # Save results
    results_path = os.path.join(save_dir, 'ml_models_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    
    return results


# ==================== VISUALIZATIONS ====================

def plot_pca_scatter(X_pca, y, au_idx, au_name, save_path):
    """Create PCA scatter plot for a specific AU"""
    plt.figure(figsize=(10, 8))
    
    # Use first two principal components
    if X_pca.shape[1] >= 2:
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.6, s=20)
        plt.colorbar(scatter, label='AU Intensity')
        plt.xlabel('First Principal Component')
        plt.ylabel('Second Principal Component')
        plt.title(f'PCA Scatter Plot - {au_name}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        print(f"  Warning: Not enough components for scatter plot ({X_pca.shape[1]} < 2)")


def plot_landmark_clustering(landmark_features, labels, au_idx, au_name, save_path):
    """Create landmark clustering visualization"""
    if landmark_features.shape[1] < 2:
        return
    
    # Use first two landmark features (or PCA if needed)
    from sklearn.decomposition import PCA
    if landmark_features.shape[1] > 2:
        pca = PCA(n_components=2)
        landmark_2d = pca.fit_transform(landmark_features)
    else:
        landmark_2d = landmark_features
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(landmark_2d[:, 0], landmark_2d[:, 1], c=labels, cmap='viridis', alpha=0.6, s=20)
    plt.colorbar(scatter, label='AU Intensity')
    plt.xlabel('Landmark Feature 1')
    plt.ylabel('Landmark Feature 2')
    plt.title(f'Landmark Clustering Map - {au_name}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_visualizations(X_train_pca, X_val_pca, y_train, y_val, landmark_features_train, 
                          landmark_features_val, save_dir):
    """Create all visualizations"""
    print("\n" + "="*60)
    print("Creating Visualizations")
    print("="*60)
    
    os.makedirs(os.path.join(save_dir, 'visualizations'), exist_ok=True)
    au_names = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
    
    # Combine train and val for visualization
    X_pca_combined = np.vstack([X_train_pca, X_val_pca])
    landmark_combined = np.vstack([landmark_features_train, landmark_features_val])
    
    for au_idx, au_name in enumerate(au_names):
        print(f"Creating visualizations for {au_name}...")
        y_combined = np.concatenate([y_train[:, au_idx], y_val[:, au_idx]])
        
        # PCA scatter plot
        pca_path = os.path.join(save_dir, 'visualizations', f'pca_scatter_{au_name}.png')
        plot_pca_scatter(X_pca_combined, y_combined, au_idx, au_name, pca_path)
        
        # Landmark clustering
        landmark_path = os.path.join(save_dir, 'visualizations', f'landmark_cluster_{au_name}.png')
        plot_landmark_clustering(landmark_combined, y_combined, au_idx, au_name, landmark_path)
    
    print(f"\nVisualizations saved to: {os.path.join(save_dir, 'visualizations')}")


# ==================== MAIN EXECUTION ====================

if __name__ == '__main__':
    # Configuration
    config = {
        'images_dir': '/kaggle/input/disfa/Images',
        'labels_dir': '/kaggle/input/disfa/Labels',
        'landmarks_dir': '/kaggle/input/disfa/FaceLandmarks',
        'subjects': ['SN001', 'SN003', 'SN004', 'SN007', 'SN009', 'SN010', 'SN013', 'SN025', 'SN027'],
        'train_subjects': ['SN001', 'SN003', 'SN004', 'SN007', 'SN009', 'SN010', 'SN013'],
        'val_subjects': ['SN025', 'SN027'],
        'num_aus': 12,
        'batch_size': 32,
        'num_workers': 4,
        'save_dir': '/kaggle/working/checkpoints',
        'pca_variance': 0.95,  # Retain 95% variance
    }
    
    # Check GPU
    print("="*60)
    print("GPU CHECK")
    print("="*60)
    gpu_available = check_gpu()
    device = torch.device('cuda' if gpu_available else 'cpu')
    
    # Load dataset
    print("\n" + "="*60)
    print("LOADING DATASET")
    print("="*60)
    train_loader, val_loader = get_data_loaders(
        images_dir=config['images_dir'],
        labels_dir=config['labels_dir'],
        landmarks_dir=config['landmarks_dir'],
        train_subjects=config['train_subjects'],
        val_subjects=config['val_subjects'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        debug=True
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Extract features
    print("\n" + "="*60)
    print("EXTRACTING FEATURES")
    print("="*60)
    print("Extracting training features...")
    X_train, y_train = extract_all_features(train_loader)
    print(f"Training features shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    
    print("\nExtracting validation features...")
    X_val, y_val = extract_all_features(val_loader)
    print(f"Validation features shape: {X_val.shape}")
    print(f"Validation labels shape: {y_val.shape}")
    
    # Separate landmark and image features for visualization
    # Assuming landmark features are first 206 (136 + 20 + 50), image features are rest (64*64=4096)
    landmark_dim = 206
    landmark_features_train = X_train[:, :landmark_dim]
    landmark_features_val = X_val[:, :landmark_dim]
    image_features_train = X_train[:, landmark_dim:]
    image_features_val = X_val[:, landmark_dim:]
    
    print(f"\nLandmark features: {landmark_dim} dimensions")
    print(f"Image intensity features: {X_train.shape[1] - landmark_dim} dimensions")
    print(f"Total combined features: {X_train.shape[1]} dimensions")
    
    # Apply PCA
    print("\n" + "="*60)
    print("APPLYING PCA")
    print("="*60)
    X_train_pca, X_val_pca, pca_model = apply_pca(X_train, X_val, variance_threshold=config['pca_variance'])
    joblib.dump(pca_model, os.path.join(config['save_dir'], 'pca_model.pkl'))
    
    # Train ML models
    print("\n" + "="*60)
    print("TRAINING ML MODELS")
    print("="*60)
    results = train_ml_models(
        X_train=X_train_pca,
        y_train=y_train,
        X_val=X_val_pca,
        y_val=y_val,
        save_dir=config['save_dir']
    )
    
    # Create visualizations
    create_visualizations(
        X_train_pca, X_val_pca, y_train, y_val,
        landmark_features_train, landmark_features_val,
        config['save_dir']
    )
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    
    au_names = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']
    
    for model_name in ['id3', 'rf', 'svm']:
        if model_name in results and len(results[model_name]['metrics']) > 0:
            metrics = results[model_name]['metrics']
            avg_val_acc = np.mean([m['val']['accuracy'] for m in metrics])
            avg_val_prec = np.mean([m['val']['precision'] for m in metrics])
            avg_val_rec = np.mean([m['val']['recall'] for m in metrics])
            avg_val_f1 = np.mean([m['val']['f1'] for m in metrics])
            
            print(f"\n{model_name.upper()}:")
            print(f"  Average Val Accuracy:  {avg_val_acc:.4f}")
            print(f"  Average Val Precision: {avg_val_prec:.4f}")
            print(f"  Average Val Recall:    {avg_val_rec:.4f}")
            print(f"  Average Val F1-Score:  {avg_val_f1:.4f}")
            
            # Find best model per AU
            print(f"\n  Best performing AUs (by F1-score):")
            au_f1_scores = [(au_names[i], m['val']['f1']) for i, m in enumerate(metrics)]
            au_f1_scores.sort(key=lambda x: x[1], reverse=True)
            for au_name, f1 in au_f1_scores[:3]:
                print(f"    {au_name}: {f1:.4f}")
    
    print(f"\nModels and results saved to: {config['save_dir']}")
    print("Training completed!")

