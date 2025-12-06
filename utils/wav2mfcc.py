"""
Utility to convert WAV files to MFCC features
Adapted from SMIL codebase
"""
import numpy as np
import librosa
import os

def wav2mfcc(wav_path, n_mfcc=13, n_fft=2048, hop_length=512):
    """
    Convert WAV file to MFCC features
    
    Args:
        wav_path: Path to WAV file
        n_mfcc: Number of MFCC coefficients
        n_fft: FFT window size
        hop_length: Hop length for STFT
    
    Returns:
        MFCC features as numpy array
    """
    try:
        # Load audio file
        y, sr = librosa.load(wav_path, sr=None)
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=n_mfcc,
            n_fft=n_fft,
            hop_length=hop_length
        )
        
        # Take mean across time to get fixed-size feature
        mfcc_mean = np.mean(mfcc, axis=1)
        
        return mfcc_mean
    except Exception as e:
        print(f"Error processing {wav_path}: {e}")
        # Return zero features if error
        return np.zeros(n_mfcc)


