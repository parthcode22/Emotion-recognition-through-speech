# check_model_features.py
"""
Script to inspect the trained model and scaler to determine expected feature count
"""

import os
import sys
import numpy as np
import joblib
import tensorflow as tf

def check_model_and_scaler():
    """Check the model and scaler to determine expected feature dimensions"""
    print("🔍 Inspecting Model and Scaler...")
    print("=" * 50)
    
    # Check if files exist
    model_path = "models/best_emotion_model.h5"
    scaler_path = "models/scaler.pkl"
    
    model_exists = os.path.exists(model_path)
    scaler_exists = os.path.exists(scaler_path)
    
    print(f"📁 Model file exists: {'✅' if model_exists else '❌'} {model_path}")
    print(f"📁 Scaler file exists: {'✅' if scaler_exists else '❌'} {scaler_path}")
    
    if not model_exists or not scaler_exists:
        print("\n❌ Missing required files. Run training first:")
        print("   python train.py")
        return
    
    # Load and inspect scaler
    print(f"\n🔍 Inspecting Scaler...")
    try:
        scaler = joblib.load(scaler_path)
        print(f"✅ Scaler loaded successfully")
        print(f"   Type: {type(scaler).__name__}")
        
        # Check scaler properties
        if hasattr(scaler, 'n_features_in_'):
            print(f"   Expected features (n_features_in_): {scaler.n_features_in_}")
        
        if hasattr(scaler, 'scale_') and scaler.scale_ is not None:
            print(f"   Feature count from scale_: {len(scaler.scale_)}")
            print(f"   Scale values: {scaler.scale_[:5]}... (showing first 5)")
        
        if hasattr(scaler, 'mean_') and scaler.mean_ is not None:
            print(f"   Feature count from mean_: {len(scaler.mean_)}")
            print(f"   Mean values: {scaler.mean_[:5]}... (showing first 5)")
        
        if hasattr(scaler, 'var_') and scaler.var_ is not None:
            print(f"   Feature count from var_: {len(scaler.var_)}")
            
    except Exception as e:
        print(f"❌ Error loading scaler: {e}")
        return
    
    # Load and inspect model
    print(f"\n🔍 Inspecting Model...")
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded successfully")
        
        # Model architecture
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        print(f"   Total parameters: {model.count_params():,}")
        
        # Expected input features (from input shape)
        input_shape = model.input_shape
        if len(input_shape) >= 2:
            expected_features = input_shape[-1]  # Last dimension is usually features
            print(f"   Expected features from input shape: {expected_features}")
        
        # Model summary (first few layers)
        print(f"\n📋 Model Architecture (first few layers):")
        model_config = model.get_config()
        if 'layers' in model_config:
            for i, layer in enumerate(model_config['layers'][:5]):
                layer_class = layer.get('class_name', 'Unknown')
                layer_config = layer.get('config', {})
                print(f"   Layer {i}: {layer_class}")
                if 'target_shape' in layer_config:
                    print(f"      Target shape: {layer_config['target_shape']}")
                if 'input_spec' in layer_config:
                    print(f"      Input spec: {layer_config['input_spec']}")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test compatibility
    print(f"\n🧪 Testing Compatibility...")
    try:
        # Get expected feature count from scaler
        if hasattr(scaler, 'n_features_in_'):
            expected_features = scaler.n_features_in_
        elif hasattr(scaler, 'scale_') and scaler.scale_ is not None:
            expected_features = len(scaler.scale_)
        else:
            print("⚠️  Cannot determine expected feature count from scaler")
            return
        
        print(f"   Testing with {expected_features} random features...")
        
        # Create dummy features
        dummy_features = np.random.randn(1, expected_features).astype(np.float32)
        
        # Test scaler
        scaled_features = scaler.transform(dummy_features)
        print(f"   ✅ Scaler transform: {dummy_features.shape} → {scaled_features.shape}")
        
        # Test model prediction
        # Reshape for LSTM if needed
        lstm_input = scaled_features.reshape(1, 1, expected_features)
        prediction = model.predict(lstm_input, verbose=0)
        print(f"   ✅ Model prediction: {lstm_input.shape} → {prediction.shape}")
        
        print(f"\n🎯 SUCCESS! Your system expects exactly {expected_features} features")
        
    except Exception as e:
        print(f"❌ Compatibility test failed: {e}")
        return
    
    # Recommendations
    print(f"\n💡 Recommendations:")
    print(f"   1. Update your feature extraction to produce exactly {expected_features} features")
    print(f"   2. The most common setup is 13 MFCC coefficients + 2 additional features = 15 total")
    print(f"   3. Make sure your EmotionPredictor uses num_features = {expected_features}")
    
    return expected_features

def suggest_feature_extraction(target_features):
    """Suggest how to extract the right number of features"""
    print(f"\n🔧 Feature Extraction Recipe for {target_features} features:")
    print("=" * 50)
    
    if target_features == 15:
        print("""
✅ Standard 15-feature setup:
   - 13 MFCC coefficients (mean values)
   - 1 Spectral centroid (mean)
   - 1 Zero crossing rate (mean)
   
📝 Code example:
   mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
   features.extend(np.mean(mfccs, axis=1))  # 13 features
   
   spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
   features.append(np.mean(spectral_centroids))  # 1 feature
   
   zcr = librosa.feature.zero_crossing_rate(y)
   features.append(np.mean(zcr))  # 1 feature
   
   # Total: 13 + 1 + 1 = 15 features
        """)
    
    elif target_features == 26:
        print("""
✅ Extended 26-feature setup:
   - 13 MFCC coefficients (mean values)
   - 13 MFCC coefficients (std values)
   
📝 Code example:
   mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
   features.extend(np.mean(mfccs, axis=1))  # 13 features
   features.extend(np.std(mfccs, axis=1))   # 13 features
   
   # Total: 13 + 13 = 26 features
        """)
    
    else:
        print(f"""
⚠️  Custom {target_features}-feature setup:
   You'll need to create a custom feature extraction that produces exactly {target_features} features.
   Common features to use:
   - MFCC coefficients (n_mfcc=13): mean and/or std
   - Spectral centroid, rolloff, bandwidth
   - Zero crossing rate
   - Chroma features (12 values)
   - Mel spectrogram features
        """)

if __name__ == "__main__":
    print("🎯 Model and Scaler Feature Inspector")
    print("This script will help you determine the correct feature count for your model")
    print()
    
    expected_features = check_model_and_scaler()
    
    if expected_features:
        suggest_feature_extraction(expected_features)
        print(f"\n🎉 Inspection complete! Update your EmotionPredictor to use {expected_features} features.")
    else:
        print(f"\n❌ Could not determine feature requirements. Check your model and scaler files.")