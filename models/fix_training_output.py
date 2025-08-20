"""
Quick script to fix scaler and model naming issues
Run this if you already trained your model
"""

import numpy as np
import joblib
from lstm_model import EmotionLSTMModel
from sklearn.preprocessing import StandardScaler

def fix_existing_training():
    print("🔧 Fixing existing training outputs...")
    
    # Load processed data to recreate scaler
    try:
        features = np.load('data/processed/features.npy')
        labels = np.load('data/processed/labels.npy')
        
        # Create model and fit scaler
        model = EmotionLSTMModel(num_features=features.shape[1], num_emotions=8)
        
        # Initialize scaler in the model if not already present
        if not hasattr(model, 'scaler'):
            model.scaler = StandardScaler()
        
        X_train, X_val, X_test, y_train, y_val, y_test = model.prepare_data(features, labels)
        
        # Save the scaler (now using correct 'scaler' attribute name)
        joblib.dump(model.scaler, 'models/scaler.pkl')
        print("✅ Scaler saved to models/scaler.pkl")
        
        # Copy model file if needed
        import shutil
        import os
        
        if os.path.exists('models/emotion_lstm_final.h5') and not os.path.exists('models/best_emotion_model.h5'):
            shutil.copy('models/emotion_lstm_final.h5', 'models/best_emotion_model.h5')
            print("✅ Model copied to best_emotion_model.h5")
        
        print("🎉 All fixes applied!")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    fix_existing_training()
