"""
Inference Script for AU Recognition
Predicts Action Units from a single image using trained models
"""

import numpy as np
from PIL import Image
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

# Import feature extraction functions from training script
from complete_training import (
    load_landmarks, normalize_landmarks, get_regional_statistics, 
    get_geometric_features, extract_image_intensity_features
)

# AU names mapping
AU_NAMES = ['AU1', 'AU2', 'AU4', 'AU5', 'AU6', 'AU9', 'AU12', 'AU15', 'AU17', 'AU20', 'AU25', 'AU26']

# AU descriptions for emotion interpretation
AU_DESCRIPTIONS = {
    'AU1': 'Inner Brow Raiser',
    'AU2': 'Outer Brow Raiser',
    'AU4': 'Brow Lowerer',
    'AU5': 'Upper Lid Raiser',
    'AU6': 'Cheek Raiser',
    'AU9': 'Nose Wrinkler',
    'AU12': 'Lip Corner Puller (Smile)',
    'AU15': 'Lip Corner Depressor',
    'AU17': 'Chin Raiser',
    'AU20': 'Lip Stretcher',
    'AU25': 'Lips Part',
    'AU26': 'Jaw Drop'
}

# Emotion mapping based on AU combinations
EMOTION_MAPPING = {
    'Happiness': ['AU12', 'AU6'],
    'Sadness': ['AU15', 'AU1', 'AU4'],
    'Surprise': ['AU1', 'AU2', 'AU5', 'AU26'],
    'Fear': ['AU1', 'AU2', 'AU4', 'AU5', 'AU20', 'AU26'],
    'Anger': ['AU4', 'AU5', 'AU7', 'AU23'],
    'Disgust': ['AU9', 'AU10', 'AU17'],
    'Neutral': []
}


def extract_landmark_features_from_file(landmark_file):
    """Extract landmark features from a landmark file"""
    landmarks = load_landmarks(landmark_file)
    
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


def extract_landmark_features_from_array(landmarks_array):
    """Extract landmark features from a numpy array of landmarks"""
    if landmarks_array is None or len(landmarks_array) == 0:
        normalized_coords = np.zeros(136)
        regional_stats = np.zeros(20)
        geometric_features = np.zeros(50)
    else:
        # Normalize landmarks
        normalized_landmarks = normalize_landmarks(landmarks_array)
        if normalized_landmarks is not None:
            normalized_coords = normalized_landmarks.flatten()
        else:
            normalized_coords = np.zeros(136)
        
        # Regional statistics
        regional_stats = get_regional_statistics(landmarks_array)
        
        # Geometric features
        geometric_features = get_geometric_features(landmarks_array)
    
    # Combine all landmark features
    landmark_features = np.concatenate([
        normalized_coords,
        regional_stats,
        geometric_features
    ])
    
    return landmark_features


def predict_au_from_image(image_path, model_dir='./checkpoints', model_type='svm', 
                          landmark_file=None, landmarks_array=None):
    """
    Predict Action Units from a single image
    
    Args:
        image_path: Path to the image file
        model_dir: Directory containing trained models
        model_type: 'id3', 'rf', or 'svm' (default: 'svm')
        landmark_file: Optional path to landmark file
        landmarks_array: Optional numpy array of landmarks (shape: [n_points, 2])
    
    Returns:
        Dictionary with AU predictions and emotion interpretation
    """
    # Check if image exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    print(f"\n{'='*60}")
    print(f"Predicting Action Units from: {os.path.basename(image_path)}")
    print(f"{'='*60}")
    
    # Load models and preprocessors
    print("\nLoading models and preprocessors...")
    
    # Load scaler
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")
    scaler = joblib.load(scaler_path)
    
    # Load PCA model
    pca_path = os.path.join(model_dir, 'pca_model.pkl')
    if not os.path.exists(pca_path):
        raise FileNotFoundError(f"PCA model not found: {pca_path}")
    pca_model = joblib.load(pca_path)
    
    # Extract features
    print("\nExtracting features...")
    
    # Extract landmark features
    if landmark_file is not None:
        landmark_features = extract_landmark_features_from_file(landmark_file)
        print(f"  ✓ Landmark features extracted from file")
    elif landmarks_array is not None:
        landmark_features = extract_landmark_features_from_array(landmarks_array)
        print(f"  ✓ Landmark features extracted from array")
    else:
        # Use zero features if no landmarks provided
        landmark_features = np.zeros(206)  # 136 + 20 + 50
        print(f"  ⚠ No landmarks provided, using zero features")
    
    # Extract image intensity features
    image_features = extract_image_intensity_features(image_path, target_size=64)
    print(f"  ✓ Image intensity features extracted (64×64)")
    
    # Combine features
    combined_features = np.concatenate([landmark_features, image_features])
    print(f"  ✓ Combined features: {combined_features.shape[0]} dimensions")
    
    # Apply PCA
    features_pca = pca_model.transform(combined_features.reshape(1, -1))
    print(f"  ✓ PCA applied: {features_pca.shape[1]} dimensions")
    
    # Apply scaling
    features_scaled = scaler.transform(features_pca)
    print(f"  ✓ Features normalized")
    
    # Load models and make predictions
    print(f"\nLoading {model_type.upper()} models and making predictions...")
    
    predictions = {}
    au_intensities = {}
    
    for au_name in AU_NAMES:
        model_path = os.path.join(model_dir, f'{model_type}_{au_name}.pkl')
        
        if not os.path.exists(model_path):
            print(f"  ⚠ Model not found for {au_name}, skipping...")
            continue
        
        # Load model
        model = joblib.load(model_path)
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        predictions[au_name] = prediction
        au_intensities[au_name] = int(prediction)
    
    # Interpret emotion
    emotion = interpret_emotion(au_intensities)
    
    # Create result dictionary
    result = {
        'image_path': image_path,
        'model_type': model_type,
        'au_predictions': au_intensities,
        'emotion': emotion,
        'au_details': {}
    }
    
    # Add AU details
    for au_name, intensity in au_intensities.items():
        result['au_details'][au_name] = {
            'intensity': intensity,
            'description': AU_DESCRIPTIONS.get(au_name, 'Unknown'),
            'active': intensity > 0
        }
    
    return result


def interpret_emotion(au_intensities, threshold=1):
    """
    Interpret emotion based on AU intensities
    
    Args:
        au_intensities: Dictionary of AU intensities
        threshold: Minimum intensity to consider AU as active
    
    Returns:
        Predicted emotion and confidence
    """
    # Find active AUs
    active_aus = [au for au, intensity in au_intensities.items() if intensity >= threshold]
    
    if len(active_aus) == 0:
        return {
            'emotion': 'Neutral',
            'confidence': 'High',
            'active_aus': []
        }
    
    # Score each emotion based on matching AUs
    emotion_scores = {}
    for emotion, required_aus in EMOTION_MAPPING.items():
        if len(required_aus) == 0:  # Neutral
            continue
        
        # Count how many required AUs are active
        matching_aus = [au for au in required_aus if au in active_aus]
        score = len(matching_aus) / len(required_aus) if len(required_aus) > 0 else 0
        emotion_scores[emotion] = {
            'score': score,
            'matching_aus': matching_aus
        }
    
    # Find best matching emotion
    if len(emotion_scores) == 0:
        return {
            'emotion': 'Neutral',
            'confidence': 'Medium',
            'active_aus': active_aus
        }
    
    best_emotion = max(emotion_scores.items(), key=lambda x: x[1]['score'])
    emotion_name, emotion_data = best_emotion
    
    # Determine confidence
    if emotion_data['score'] >= 0.7:
        confidence = 'High'
    elif emotion_data['score'] >= 0.4:
        confidence = 'Medium'
    else:
        confidence = 'Low'
    
    return {
        'emotion': emotion_name,
        'confidence': confidence,
        'score': emotion_data['score'],
        'active_aus': active_aus,
        'matching_aus': emotion_data['matching_aus']
    }


def print_prediction_results(result):
    """Print prediction results in a formatted way"""
    print(f"\n{'='*60}")
    print("PREDICTION RESULTS")
    print(f"{'='*60}")
    
    print(f"\nImage: {os.path.basename(result['image_path'])}")
    print(f"Model: {result['model_type'].upper()}")
    
    print(f"\n{'Action Unit Predictions:':<30}")
    print("-" * 60)
    for au_name, details in result['au_details'].items():
        intensity = details['intensity']
        active = "✓" if details['active'] else " "
        description = details['description']
        print(f"  {active} {au_name:<6} Intensity: {intensity}/5  -  {description}")
    
    print(f"\n{'Emotion Interpretation:':<30}")
    print("-" * 60)
    emotion_data = result['emotion']
    print(f"  Predicted Emotion: {emotion_data['emotion']}")
    print(f"  Confidence: {emotion_data['confidence']}")
    if 'score' in emotion_data:
        print(f"  Match Score: {emotion_data['score']:.2%}")
    print(f"  Active AUs: {', '.join(emotion_data.get('active_aus', []))}")
    if 'matching_aus' in emotion_data and len(emotion_data['matching_aus']) > 0:
        print(f"  Matching AUs: {', '.join(emotion_data['matching_aus'])}")
    
    print(f"\n{'='*60}")


def predict_batch(image_paths, model_dir='./checkpoints', model_type='svm'):
    """Predict AUs for multiple images"""
    results = []
    for image_path in image_paths:
        try:
            result = predict_au_from_image(image_path, model_dir, model_type)
            results.append(result)
            print_prediction_results(result)
        except Exception as e:
            print(f"\nError processing {image_path}: {e}")
            results.append(None)
    return results


# ==================== MAIN EXECUTION ====================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict Action Units from images')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--model_dir', type=str, default='./checkpoints', 
                       help='Directory containing trained models')
    parser.add_argument('--model_type', type=str, default='svm', choices=['id3', 'rf', 'svm'],
                       help='Model type to use for prediction')
    parser.add_argument('--landmark_file', type=str, default=None,
                       help='Optional path to landmark file')
    
    args = parser.parse_args()
    
    # Predict
    try:
        result = predict_au_from_image(
            image_path=args.image,
            model_dir=args.model_dir,
            model_type=args.model_type,
            landmark_file=args.landmark_file
        )
        
        # Print results
        print_prediction_results(result)
        
        # Save results to file
        output_file = os.path.join(args.model_dir, 'prediction_result.json')
        import json
        # Convert numpy types to native Python types for JSON
        result_json = {
            'image_path': result['image_path'],
            'model_type': result['model_type'],
            'au_predictions': {k: int(v) for k, v in result['au_predictions'].items()},
            'emotion': result['emotion']['emotion'],
            'confidence': result['emotion']['confidence']
        }
        
        with open(output_file, 'w') as f:
            json.dump(result_json, f, indent=2)
        
        print(f"\nResults saved to: {output_file}")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


