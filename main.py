"""
Main script to run your emotion recognition system
This is like the control center of your project
"""

import sys
import os
from models.prediction_pipeline import EmotionPredictor

def main():
    print("🎤 Speech Emotion Recognition System")
    print("=" * 40)
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python main.py <audio_file_path>")
        print("Example: python main.py data/raw/sample.wav")
        return
    
    audio_file = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(audio_file):
        print(f"❌ File not found: {audio_file}")
        return
    
    try:
        # Define paths
        model_path = "models/best_emotion_model.h5"
        scaler_path = "models/scalar.pkl"  # Using your correct filename
        
        print(f"Loading model from: {model_path}")
        print(f"Loading scaler from: {scaler_path}")
        
        # Create predictor with both paths (only once!)
        predictor = EmotionPredictor(model_path, scaler_path)
        
        print(f"Analyzing audio file: {audio_file}")
        result = predictor.predict_single_audio(audio_file)
        
        if 'error' not in result:
            print("\n🎉 Analysis Complete!")
            print(f"🎯 Result: {result['formatted']}")
            print(f"🎲 Confidence: {result['confidence']:.2%}")
            
            print("\n📊 All Emotion Probabilities:")
            for emotion, prob in result['all_probabilities'].items():
                emoji = predictor.emoji_mapper.get_emoji(emotion)
                bar = "█" * int(prob * 20)  # Simple progress bar
                print(f"  {emoji} {emotion:<10}: {bar:<20} {prob:.1%}")
        else:
            print(f"❌ Error: {result['error']}")
    
    except Exception as e:
        print(f"❌ Failed to run prediction: {str(e)}")

if __name__ == "__main__":
    main()