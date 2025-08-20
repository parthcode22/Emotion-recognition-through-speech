# models/preprocessing.py
"""
Audio preprocessing for emotion recognition
Extracts MFCC, pitch, and energy features from RAVDESS dataset
"""

import os
import numpy as np
import librosa
import pandas as pd
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class EmotionAudioPreprocessor:
    def __init__(self):
        self.emotion_map = {
            '01': 0, '02': 1, '03': 2, '04': 3,
            '05': 4, '06': 5, '07': 6, '08': 7
        }
        self.emotion_labels = [
            'neutral', 'calm', 'happy', 'sad', 
            'angry', 'fearful', 'disgust', 'surprised'
        ]
        
    def extract_features(self, file_path):
        """Extract MFCC, pitch, and energy from audio file"""
        try:
            # Load audio (3 seconds max for consistency)
            audio, sr = librosa.load(file_path, sr=22050, duration=3.0)
            
            # 1. MFCC features (13 coefficients)
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc, axis=1)
            
            # 2. Pitch extraction
            pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            mean_pitch = np.mean(pitch_values) if pitch_values else 0.0
            
            # 3. Energy (RMS)
            rms = librosa.feature.rms(y=audio)
            mean_energy = np.mean(rms)
            
            # Combine: 13 MFCC + 1 pitch + 1 energy = 15 features
            features = np.concatenate([mfcc_mean, [mean_pitch, mean_energy]])
            return features
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return np.zeros(15)
    
    def get_emotion_label(self, filename):
        """Extract emotion from RAVDESS filename"""
        try:
            emotion_code = filename.split('-')[2]
            return self.emotion_map.get(emotion_code, 0)
        except:
            return 0
    
    def process_dataset(self, raw_path='data/raw', processed_path='data/processed'):
        """Process entire RAVDESS dataset"""
        os.makedirs(processed_path, exist_ok=True)
        
        if not os.path.exists(raw_path):
            print(f"❌ {raw_path} not found! Download RAVDESS dataset first.")
            return False
        
        print("🎵 Processing RAVDESS dataset...")
        
        all_features, all_labels, all_paths = [], [], []
        actor_folders = [f for f in os.listdir(raw_path) if f.startswith('Actor_')]
        
        if not actor_folders:
            print("❌ No Actor folders found!")
            return False
        
        # Count total files
        total_files = sum(
            len([f for f in os.listdir(os.path.join(raw_path, actor)) if f.endswith('.wav')])
            for actor in actor_folders if os.path.isdir(os.path.join(raw_path, actor))
        )
        
        print(f"📊 Found {len(actor_folders)} actors, {total_files} files")
        
        # Process with progress bar
        with tqdm(total=total_files, desc="Extracting features") as pbar:
            for actor in sorted(actor_folders):
                actor_path = os.path.join(raw_path, actor)
                if not os.path.isdir(actor_path):
                    continue
                    
                wav_files = [f for f in os.listdir(actor_path) if f.endswith('.wav')]
                for wav_file in sorted(wav_files):
                    file_path = os.path.join(actor_path, wav_file)
                    
                    features = self.extract_features(file_path)
                    emotion = self.get_emotion_label(wav_file)
                    
                    all_features.append(features)
                    all_labels.append(emotion)
                    all_paths.append(file_path)
                    
                    pbar.update(1)
        
        # Save processed data
        self.save_data(all_features, all_labels, all_paths, processed_path)
        return True
    
    def save_data(self, features, labels, paths, processed_path):
        """Save all processed files"""
        features_arr = np.array(features)
        labels_arr = np.array(labels)
        paths_arr = np.array(paths)
        
        # Save numpy files
        np.save(f'{processed_path}/features.npy', features_arr)
        np.save(f'{processed_path}/labels.npy', labels_arr)
        np.save(f'{processed_path}/file_paths.npy', paths_arr)
        
        # Create metadata
        emotion_counts = {
            self.emotion_labels[i]: int(np.sum(labels_arr == i))
            for i in range(len(self.emotion_labels))
        }
        
        metadata = {
            'dataset_info': {
                'total_files': len(features),
                'num_features': features_arr.shape[1],
                'feature_names': [f'mfcc_{i+1}' for i in range(13)] + ['pitch', 'energy'],
                'emotion_labels': self.emotion_labels,
                'emotion_distribution': emotion_counts
            }
        }
        
        with open(f'{processed_path}/metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✅ Saved processed data:")
        print(f"   Features: {features_arr.shape}")
        print(f"   Labels: {labels_arr.shape}")
        print(f"   Files: features.npy, labels.npy, file_paths.npy, metadata.json")
        
        # Print emotion distribution
        print(f"\n🎭 Emotion distribution:")
        for emotion, count in emotion_counts.items():
            print(f"   {emotion:10}: {count:3d} files")

def main():
    preprocessor = EmotionAudioPreprocessor()
    success = preprocessor.process_dataset()
    
    if success:
        print("\n🎉 Day 1 Complete! Ready for model training.")
    else:
        print("\n❌ Processing failed. Check your data structure.")

def extract_features(audio_path):
    """Convenience wrapper for prediction pipeline"""
    processor = EmotionAudioPreprocessor()
    return processor.extract_features(audio_path)


if __name__ == "__main__":
    main()