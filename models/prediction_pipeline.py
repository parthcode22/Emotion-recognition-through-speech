"""
This is the main brain of your system. It:
1. Takes an audio file
2. Extracts features (using your existing code)
3. Runs your trained model
4. Returns emotion + emoji
"""

import numpy as np
import tensorflow as tf
import joblib
import librosa
import sys
import os

# Add parent directory to path so we can import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Now import the emoji mapper
try:
    from utils.emoji_mapping import EmotionEmojiMapper
except ImportError:
    # If still can't import, create a simple inline version
    class EmotionEmojiMapper:
        def __init__(self):
            self.emotion_to_emoji = {
                'neutral': '😐', 'calm': '😌', 'happy': '😊', 'sad': '😢',
                'angry': '😠', 'fearful': '😨', 'disgust': '🤢', 'surprised': '😲'
            }
        
        def get_emoji(self, emotion_name):
            return self.emotion_to_emoji.get(emotion_name, '❓')
        
        def get_emotion_with_emoji(self, emotion_name, confidence):
            emoji = self.get_emoji(emotion_name)
            return f"{emotion_name.title()} {emoji} ({confidence:.1%})"

class EmotionPredictor:
    def __init__(self, model_path='models/best_emotion_model.h5', scaler_path='models/scalar.pkl'):
        """
        Load your trained model and scaler
        """
        print("Loading trained model...")
        self.model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        
        # Load the scaler used during training
        try:
            self.scaler = joblib.load(scaler_path)
            print("✅ Scaler loaded successfully!")
        except FileNotFoundError:
            print("⚠️  Scaler not found, predictions might be inaccurate")
            self.scaler = None
        
        # Create emoji mapper
        self.emoji_mapper = EmotionEmojiMapper()
        
        # These match your EXACT model training labels - UPDATE IF NEEDED
        self.emotion_labels = [
            'neutral', 'calm', 'happy', 'sad',
            'angry', 'fearful', 'disgust', 'surprised'
        ]
        
        print(f"Predicting emotions: {self.emotion_labels}")
    
    def extract_features(self, audio_file_path):
        """
        Extract exactly 15 features from audio file:
        - 13 MFCC coefficients
        - 1 mean chroma feature
        - 1 spectral contrast mean
        """
        try:
            # Load audio
            y, sr = librosa.load(audio_file_path, sr=22050, duration=30)
            
            # 1. Extract 13 MFCC features
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfccs_mean = np.mean(mfccs.T, axis=0)
            
            # 2. Extract single mean chroma feature (fixes chroma_stft error)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            chroma_mean = np.array([np.mean(chroma)])  # Keep as array to maintain dims
            
            # 3. Extract spectral contrast mean
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
            contrast_mean = np.array([np.mean(contrast)])
            
            # Combine features to make exactly 15 features total
            features = np.concatenate([
                mfccs_mean,    # 13 features
                chroma_mean,   # 1 feature
                contrast_mean  # 1 feature
            ])
            
            return features
            
        except Exception as e:
            print(f"❌ Feature extraction failed: {e}")
            return None
    
    def predict_single_audio(self, audio_file_path):
        """
        Main function: audio file → emotion + emoji
        This is what you'll call to get predictions
        """
        try:
            print(f"🎵 Analyzing: {audio_file_path}")
            
            # Step 1: Extract features
            features = self.extract_features(audio_file_path)
            
            if features is None:
                return {
                    'error': 'Feature extraction failed',
                    'emotion': 'unknown',
                    'emoji': '❓',
                    'confidence': 0.0
                }
            
            # Step 2: Prepare features for model (apply same scaling as training)
            if self.scaler is not None:
                features = self.scaler.transform(features.reshape(1, -1))
            else:
                features = features.reshape(1, -1)
            
            print(f"📊 Feature shape: {features.shape}")
            
            # Step 3: Get prediction from model
            predictions = self.model.predict(features, verbose=0)
            
            # Step 4: Find the emotion with highest probability
            predicted_index = np.argmax(predictions[0])
            confidence = predictions[0][predicted_index]
            predicted_emotion = self.emotion_labels[predicted_index]
            
            # Step 5: Get emoji
            emoji = self.emoji_mapper.get_emoji(predicted_emotion)
            
            # Step 6: Create result dictionary
            result = {
                'emotion': predicted_emotion,
                'emoji': emoji,
                'confidence': float(confidence),
                'formatted': self.emoji_mapper.get_emotion_with_emoji(predicted_emotion, confidence),
                'all_probabilities': {}
            }
            
            # Add all emotion probabilities
            for i, label in enumerate(self.emotion_labels):
                result['all_probabilities'][label] = float(predictions[0][i])
            
            return result
            
        except Exception as e:
            print(f"❌ Error processing {audio_file_path}: {str(e)}")
            return {
                'error': str(e),
                'emotion': 'unknown',
                'emoji': '❓',
                'confidence': 0.0
            }

# Test function
def test_predictor():
    """
    Test function - replace with your actual file paths
    """
    try:
        print("🧪 Testing EmotionPredictor...")
        
        # Test model loading
        predictor = EmotionPredictor(
            model_path='models/best_emotion_model.h5',
            scaler_path='models/scalar.pkl'
        )
        
        print("✅ EmotionPredictor loaded successfully!")
        print(f"📊 Emotion labels: {predictor.emotion_labels}")
        print(f"🎭 Emoji test: {predictor.emoji_mapper.get_emoji('happy')}")
        
        print("\n🎯 Ready to process audio files!")
        print("Usage: predictor.predict_single_audio('path/to/your/audio.wav')")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    test_predictor()
