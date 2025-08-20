# models/lstm_model.py
"""
LSTM model architecture for emotion recognition
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

class EmotionLSTMModel:
    def _init_(self, num_features=15, num_emotions=8, sequence_length=1):
        self.num_features = num_features
        self.num_emotions = num_emotions
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = StandardScaler()
        self.emotion_labels = [
            'neutral', 'calm', 'happy', 'sad', 
            'angry', 'fearful', 'disgust', 'surprised'
        ]
    
    def create_model(self):
        """Create LSTM model architecture"""
        model = Sequential([
            # Input layer - reshape for LSTM
            tf.keras.layers.Reshape((self.sequence_length, self.num_features), 
                                  input_shape=(self.num_features,)),
            
            # LSTM layers
            LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            LSTM(32, return_sequences=False, dropout=0.3, recurrent_dropout=0.3),
            BatchNormalization(),
            
            # Dense layers
            Dense(32, activation='relu'),
            Dropout(0.5),
            
            Dense(16, activation='relu'),
            Dropout(0.3),
            
            # Output layer
            Dense(self.num_emotions, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def prepare_data(self, features, labels, test_size=0.2, val_size=0.25):
        """Prepare data for training"""
        print("🔧 Fixing existing training outputs...")
        print("📊 Preparing data...")
        
        # Ensure we have the right data types
        features = np.array(features, dtype=np.float32)
        labels = np.array(labels, dtype=np.int32)
        
        # Check for any invalid values
        if np.isnan(features).any():
            print("⚠  Warning: NaN values found in features, replacing with 0")
            features = np.nan_to_num(features)
        
        if np.isinf(features).any():
            print("⚠  Warning: Infinite values found in features, replacing with 0")
            features = np.nan_to_num(features)
        
        # Normalize features
        try:
            features_scaled = self.scaler.fit_transform(features)
        except Exception as e:
            print(f"❌ Error during feature scaling: {e}")
            raise
        
        # Split data
        try:
            X_temp, X_test, y_temp, y_test = train_test_split(
                features_scaled, labels, test_size=test_size, random_state=42, stratify=labels
            )
            
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
            )
        except Exception as e:
            print(f"❌ Error during data splitting: {e}")
            raise
        
        print(f"✅ Data split:")
        print(f"   Training: {X_train.shape[0]} samples")
        print(f"   Validation: {X_val.shape[0]} samples") 
        print(f"   Test: {X_test.shape[0]} samples")
        
        # Reshape data for LSTM (add sequence dimension)
        X_train = X_train.reshape(X_train.shape[0], self.sequence_length, self.num_features)
        X_val = X_val.reshape(X_val.shape[0], self.sequence_length, self.num_features)
        X_test = X_test.reshape(X_test.shape[0], self.sequence_length, self.num_features)
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train the LSTM model"""
        print("🚀 Starting model training...")
        
        if self.model is None:
            print("Creating model architecture...")
            self.create_model()
        
        # Print model summary
        print("\n📋 Model Architecture:")
        self.model.summary()
        
        # Ensure models directory exists
        os.makedirs('models', exist_ok=True)
        
        # Callbacks
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True, monitor='val_loss'),
            ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-7, verbose=1),
            ModelCheckpoint('models/best_emotion_model.h5', save_best_only=True, monitor='val_accuracy')
        ]
        
        # Train model
        try:
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=1
            )
        except Exception as e:
            print(f"❌ Error during training: {e}")
            raise
        
        print("✅ Training completed!")
        return history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        print("📊 Evaluating model...")
        
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        try:
            # Predictions
            y_pred_proba = self.model.predict(X_test, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            
            # Accuracy
            test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)[1]
            print(f"🎯 Test Accuracy: {test_accuracy:.4f}")
            
            # Classification report
            print("\n📋 Classification Report:")
            print(classification_report(y_test, y_pred, target_names=self.emotion_labels))
            
            # Confusion matrix
            self.plot_confusion_matrix(y_test, y_pred)
            
            return test_accuracy, y_pred, y_pred_proba
            
        except Exception as e:
            print(f"❌ Error during evaluation: {e}")
            raise
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        try:
            cm = confusion_matrix(y_true, y_pred)
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.emotion_labels,
                       yticklabels=self.emotion_labels)
            plt.title('Confusion Matrix - Emotion Recognition')
            plt.xlabel('Predicted Emotion')
            plt.ylabel('True Emotion')
            plt.tight_layout()
            
            # Ensure models directory exists
            os.makedirs('models', exist_ok=True)
            plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()  # Close the plot to save memory
            print("📊 Confusion matrix saved as 'models/confusion_matrix.png'")
            
        except Exception as e:
            print(f"⚠  Warning: Could not create confusion matrix: {e}")
    
    def plot_training_history(self, history):
        """Plot training history"""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
            
            # Accuracy plot
            ax1.plot(history.history['accuracy'], label='Training Accuracy')
            ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
            ax1.set_title('Model Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy')
            ax1.legend()
            ax1.grid(True)
            
            # Loss plot
            ax2.plot(history.history['loss'], label='Training Loss')
            ax2.plot(history.history['val_loss'], label='Validation Loss')
            ax2.set_title('Model Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            
            # Ensure models directory exists
            os.makedirs('models', exist_ok=True)
            plt.savefig('models/training_history.png', dpi=300, bbox_inches='tight')
            plt.close()  # Close the plot to save memory
            print("📈 Training history saved as 'models/training_history.png'")
            
        except Exception as e:
            print(f"⚠  Warning: Could not create training history plot: {e}")
    
    def predict_emotion(self, features):
        """Predict emotion from features"""
        if self.model is None:
            print("❌ Model not trained yet!")
            return None
        
        try:
            # Ensure features are the right shape and type
            if len(features.shape) == 1:
                features = features.reshape(1, -1)
            
            # Normalize features
            features_scaled = self.scaler.transform(features)
            
            # Reshape for LSTM
            features_reshaped = features_scaled.reshape(features_scaled.shape[0], self.sequence_length, self.num_features)
            
            # Predict
            prediction = self.model.predict(features_reshaped, verbose=0)
            emotion_idx = np.argmax(prediction)
            confidence = prediction[0][emotion_idx]
            
            return {
                'emotion': self.emotion_labels[emotion_idx],
                'confidence': float(confidence),
                'all_probabilities': {
                    self.emotion_labels[i]: float(prediction[0][i]) 
                    for i in range(len(self.emotion_labels))
                }
            }
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            return None
    
    def save_model(self, filepath='models/emotion_lstm_model.h5'):
        """Save trained model"""
        if self.model is None:
            print("❌ No model to save!")
            return False
        
        try:
            # Ensure models directory exists
            os.makedirs('models', exist_ok=True)
            self.model.save(filepath)
            print(f"✅ Model saved as {filepath}")
            return True
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            return False
    
    def save_scaler(self, filepath='models/scaler.pkl'):
        """Save the trained scaler"""
        if self.scaler is None:
            print("❌ No scaler to save!")
            return False
        
        try:
            # Ensure models directory exists
            os.makedirs('models', exist_ok=True)
            joblib.dump(self.scaler, filepath)
            print(f"✅ Scaler saved as {filepath}")
            return True
        except Exception as e:
            print(f"❌ Error saving scaler: {e}")
            return False
    
    def load_model(self, filepath='models/emotion_lstm_model.h5'):
        """Load pre-trained model"""
        if os.path.exists(filepath):
            try:
                self.model = tf.keras.models.load_model(filepath)
                print(f"✅ Model loaded from {filepath}")
                return True
            except Exception as e:
                print(f"❌ Error loading model: {e}")
                return False
        else:
            print(f"❌ Model file not found: {filepath}")
            return False
    
    def load_scaler(self, filepath='models/scaler.pkl'):
        """Load the trained scaler"""
        if os.path.exists(filepath):
            try:
                self.scaler = joblib.load(filepath)
                print(f"✅ Scaler loaded from {filepath}")
                return True
            except Exception as e:
                print(f"❌ Error loading scaler: {e}")
                return False
        else:
            print(f"❌ Scaler file not found: {filepath}")
            return False

def main():
    """Test the model creation"""
    print("🧠 Testing LSTM Model Architecture...")
    
    # Create model instance
    emotion_model = EmotionLSTMModel()
    
    # Create model
    model = emotion_model.create_model()
    
    print("\n📋 Model created successfully!")
    print(f"Total parameters: {model.count_params():,}")
    
    # Test with dummy data
    dummy_features = np.random.random((100, 15))
    dummy_labels = np.random.randint(0, 8, 100)
    
    X_train, X_val, X_test, y_train, y_val, y_test = emotion_model.prepare_data(
        dummy_features, dummy_labels
    )
    
    print("✅ Data preparation test passed!")
    print("🎯 Ready for actual training with real data!")

if _name_ == "_main_":
    main()