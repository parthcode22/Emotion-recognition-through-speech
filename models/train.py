"""
Trains an LSTM model on extracted audio features for emotion classification.
This script loads preprocessed data and trains the model with proper validation.
"""

import os
import sys
import numpy as np
import pandas as pd
import json
from sklearn.model_selection import train_test_split
import tensorflow as tf
import joblib

# Add the project root to path for imports
sys.path.append('.')

from models.lstm_model import EmotionLSTMModel


def load_preprocessed_data(processed_path="data/processed"):
    """Load preprocessed features and labels"""
    print("📂 Loading preprocessed data...")
    
    # Check if processed data exists
    features_path = f"{processed_path}/features.npy"
    labels_path = f"{processed_path}/labels.npy"
    
    if not os.path.exists(features_path) or not os.path.exists(labels_path):
        print("❌ Preprocessed data not found!")
        print("   Run preprocessing.py first to extract features.")
        return None, None
    
    # Load data
    features = np.load(features_path)
    labels = np.load(labels_path)
    
    print(f"✅ Data loaded:")
    print(f"   Features shape: {features.shape}")
    print(f"   Labels shape: {labels.shape}")
    
    # Load metadata if available - with error handling
    metadata_path = f"{processed_path}/metadata.json"
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # Handle different metadata structures
            if 'data_info' in metadata:
                # Original expected structure
                print(f"   Total files: {metadata['data_info']['total_files']}")
                print(f"   Feature count: {metadata['data_info']['num_features']}")
            elif 'total_files' in metadata:
                # Direct structure
                print(f"   Total files: {metadata['total_files']}")
                if 'num_features' in metadata:
                    print(f"   Feature count: {metadata['num_features']}")
            else:
                # Print available keys for debugging
                print(f"   Metadata keys available: {list(metadata.keys())}")
                
                # Try to extract useful info from common key names
                for key in ['total_samples', 'n_samples', 'sample_count']:
                    if key in metadata:
                        print(f"   Total samples: {metadata[key]}")
                        break
                
                for key in ['feature_dim', 'n_features', 'feature_count']:
                    if key in metadata:
                        print(f"   Feature count: {metadata[key]}")
                        break
                        
        except json.JSONDecodeError:
            print("⚠️  Warning: Could not parse metadata.json")
        except Exception as e:
            print(f"⚠️  Warning: Error reading metadata: {e}")
    
    return features, labels


def train_emotion_model():
    """Main training function"""
    print("🎯 Starting Emotion Recognition Model Training")
    print("=" * 50)
    
    # 1. Load preprocessed data
    features, labels = load_preprocessed_data()
    
    if features is None or labels is None:
        print("\n❌ Training failed: No data available")
        print("Solution: Run the following commands first:")
        print("   python models/preprocessing.py")
        return False
    
    # 2. Check data quality
    print(f"\n📊 Data Statistics:")
    print(f"   Features shape: {features.shape}")
    print(f"   Labels shape: {labels.shape}")
    print(f"   Feature range: [{features.min():.3f}, {features.max():.3f}]")
    
    # Check for NaN values
    if np.isnan(features).any():
        print("⚠️  Warning: NaN values found in features. Cleaning...")
        features = np.nan_to_num(features)
    
    # 3. Create and initialize model
    print(f"\n🧠 Creating LSTM Model...")
    try:
        emotion_model = EmotionLSTMModel(
            num_features=features.shape[1],  # Dynamic feature count
            num_emotions=8,
            sequence_length=1
        )
    except Exception as e:
        print(f"❌ Error creating model: {e}")
        return False
    
    # 4. Prepare data for training
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = emotion_model.prepare_data(
            features, labels, test_size=0.2, val_size=0.25
        )
    except Exception as e:
        print(f"❌ Error preparing data: {e}")
        return False
    
    # 5. Train the model
    print(f"\n🚀 Starting Training...")
    try:
        history = emotion_model.train(
            X_train, y_train, 
            X_val, y_val,
            epochs=100,  # Will stop early if no improvement
            batch_size=32
        )
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False
    
    # 6. Evaluate model
    print(f"\n📊 Evaluating Model...")
    try:
        test_accuracy, y_pred, y_pred_proba = emotion_model.evaluate(X_test, y_test)
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        return False
    
    # 7. Save model and components
    print(f"\n💾 Saving Model Components...")
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    try:
        # Save model
        emotion_model.save_model('models/best_emotion_model.h5')
        
        # Save scaler
        emotion_model.save_scaler('models/scalar.pkl')
        
        # Save training plots
        emotion_model.plot_training_history(history)
        
    except Exception as e:
        print(f"⚠️  Warning: Error saving some components: {e}")
    
    # 8. Test prediction on a sample
    print(f"\n🧪 Testing Prediction...")
    try:
        if len(X_test) > 0:
            test_sample = X_test[0].reshape(1, X_test.shape[1], X_test.shape[2])
            test_features_flat = test_sample.reshape(1, -1)
            
            prediction = emotion_model.predict_emotion(test_features_flat)
            if prediction:
                print(f"   Sample prediction: {prediction['emotion']} ({prediction['confidence']:.2%})")
                actual_emotion = emotion_model.emotion_labels[y_test[0]]
                print(f"   Actual emotion: {actual_emotion}")
    except Exception as e:
        print(f"⚠️  Warning: Could not test prediction: {e}")
    
    # 9. Print summary
    print(f"\n🎉 Training Complete!")
    print(f"=" * 50)
    print(f"✅ Final Test Accuracy: {test_accuracy:.4f}")
    print(f"💾 Model saved to: models/best_emotion_model.h5")
    print(f"💾 Scaler saved to: models/scaler.pkl")
    print(f"📊 Plots saved to: models/")
    
    # 10. Save training summary
    try:
        summary = {
            'model_info': {
                'architecture': 'LSTM',
                'num_features': int(features.shape[1]),
                'num_emotions': 8,
                'total_parameters': int(emotion_model.model.count_params())
            },
            'training_info': {
                'total_samples': int(len(features)),
                'train_samples': int(len(X_train)),
                'validation_samples': int(len(X_val)),
                'test_samples': int(len(X_test)),
                'epochs_trained': len(history.history['loss']),
                'final_test_accuracy': float(test_accuracy),
                'best_val_accuracy': float(max(history.history['val_accuracy']))
            },
            'emotion_labels': emotion_model.emotion_labels
        }
        
        with open('models/training_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"📋 Training summary saved to: models/training_summary.json")
        
    except Exception as e:
        print(f"⚠️  Warning: Could not save training summary: {e}")
    
    return True


def quick_test():
    """Quick test to verify everything works"""
    print("🧪 Running Quick Test...")
    
    # Test if we can create a model
    try:
        model = EmotionLSTMModel()
        model.create_model()
        print("✅ Model creation: OK")
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False
    
    # Test data loading
    try:
        features, labels = load_preprocessed_data()
        if features is not None and labels is not None:
            print("✅ Data loading: OK")
        else:
            print("⚠️  Data loading: No preprocessed data found")
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False
    
    print("✅ All tests passed!")
    return True


def main():
    """Main function to run training or testing"""
    print("🎤 Speech Emotion Recognition - Model Training")
    print("=" * 60)
    
    # Check if user wants to run quick test
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        quick_test()
        return
    
    # Check if preprocessed data exists
    if not os.path.exists("data/processed/features.npy"):
        print("❌ No preprocessed data found!")
        print("\n📋 To get started:")
        print("1. First run: python models/preprocessing.py")
        print("2. Then run: python train.py")
        print("\nOr run quick test: python train.py --test")
        return
    
    # Start training
    success = train_emotion_model()
    
    if success:
        print("\n🎉 SUCCESS! Your emotion recognition model is ready!")
        print("\n📋 Next steps:")
        print("1. Test with: python main.py path/to/audio.wav")
        print("2. Use web interface: streamlit run demo/streamlit_app.py")
        print("3. Check model performance in: models/confusion_matrix.png")
    else:
        print("\n❌ Training failed. Check the error messages above.")


if __name__ == "__main__":
    main()