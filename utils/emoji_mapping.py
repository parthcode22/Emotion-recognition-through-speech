# utils/emoji_mapping.py
"""
Emoji mapping utility for emotion recognition
Maps emotion labels to appropriate emojis for better visualization
"""

# utils/emoji_mapping.py
"""
Emoji mapping utility for emotion recognition
Maps emotion labels to appropriate emojis for better visualization
"""

class EmotionEmojiMapper:
    def __init__(self):
        """Initialize the emotion to emoji mapping"""
        self.emotion_to_emoji = {
            'neutral': '😐',
            'calm': '😌',
            'happy': '😊',
            'sad': '😢',
            'angry': '😠',
            'fearful': '😨',
            'disgust': '🤢',
            'surprised': '😲'
        }
        self.default_emoji = '❓'
    
    def get_emoji(self, emotion_name):
        """Get emoji for given emotion"""
        return self.emotion_to_emoji.get(emotion_name.lower(), self.default_emoji)
    
    def get_emotion_with_emoji(self, emotion_name, confidence):
        """Format emotion prediction with emoji and confidence"""
        emoji = self.get_emoji(emotion_name)
        return f"{emotion_name.title()} {emoji} (Confidence: {confidence:.1%})"

    # --- Original methods below remain unchanged ---
    def get_color(self, emotion):
        """Original method - unchanged"""
        # ... (keep original implementation) ...
    
    def get_all_supported_emotions(self):
        """Original method - unchanged"""
        # ... (keep original implementation) ...
    
    def add_emotion_mapping(self, emotion, emoji, color=None):
        """Original method - unchanged"""
        # ... (keep original implementation) ...
    
    def remove_emotion_mapping(self, emotion):
        """Original method - unchanged"""
        # ... (keep original implementation) ...
    
    def get_emotion_info(self, emotion):
        """Original method - unchanged"""
        # ... (keep original implementation) ...
    
    def create_emotion_legend(self, emotions_list):
        """Original method - unchanged"""
        # ... (keep original implementation) ...

# --- Original test function remains unchanged ---
def test_emoji_mapping():
    """Original test function - unchanged"""
    # ... (keep original implementation) ...

if __name__ == "__main__":
    test_emoji_mapping()
