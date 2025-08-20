"""
Complete Streamlit App for Speech Emotion Recognition
This is your main interface - everything runs from here!
"""

import streamlit as st
import tempfile
import os
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Add current directory to path for imports
sys.path.append('.')

# Page configuration
st.set_page_config(
    page_title="🎤 Emotion Recognition System",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .emotion-result {
        text-align: center;
        padding: 2rem;
        background: #f8f9fa;
        border-radius: 15px;
        margin: 1rem 0;
    }
    .emoji-display {
        font-size: 120px;
        margin: 20px 0;
    }
    .status-success {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .status-error {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown("""
<div class="main-header">
    <h1>🎤 Speech Emotion Recognition System</h1>
    <p>Upload audio files and discover emotions with AI! 🎭</p>
</div>
""", unsafe_allow_html=True)

# Sidebar for system status and controls
st.sidebar.title("🔧 System Control")

# System status check
def check_system_status():
    """Check if all required files exist"""
    status = {
        "model_file": os.path.exists("models/best_emotion_model.h5"),
        "scaler_file": os.path.exists("models/scalar.pkl"),
        "emoji_mapping": os.path.exists("utils/emoji_mapping.py"),
        "preprocessing": os.path.exists("models/preprocessing.py")
    }
    return status

# Load model with caching
@st.cache_resource
def load_emotion_predictor():
    """Load the emotion prediction model"""
    try:
        from models.prediction_pipeline import EmotionPredictor
        predictor = EmotionPredictor(
            model_path="models/best_emotion_model.h5",
            scaler_path="models/scalar.pkl"
        )
        return predictor, None
    except Exception as e:
        return None, str(e)

# System status in sidebar
st.sidebar.subheader("📊 System Status")
status = check_system_status()

for component, exists in status.items():
    icon = "✅" if exists else "❌"
    st.sidebar.write(f"{icon} {component.replace('_', ' ').title()}")

# Load model
predictor, error = load_emotion_predictor()

if predictor is None:
    st.sidebar.markdown("""
    <div class="status-error">
        <strong>❌ System Error</strong><br>
        Model failed to load. Check file paths and dependencies.
    </div>
    """, unsafe_allow_html=True)
    
    # Show detailed error in main area
    st.error("🚨 System Initialization Failed")
    st.write("**Error Details:**", error)
    
    st.markdown("### 🔧 Troubleshooting Steps:")
    st.markdown("""
    1. **Check file paths**: Ensure these files exist:
       - `models/best_emotion_model.h5`
       - `models/scaler.pkl`
       - `utils/emoji_mapping.py`
       - `models/preprocessing.py`
    
    2. **Install dependencies**:
       ```bash
       pip install tensorflow librosa numpy streamlit soundfile matplotlib pandas joblib scikit-learn
       ```
    
    3. **Check model files**: Make sure your trained model is properly saved.
    """)
    st.stop()

else:
    st.sidebar.markdown("""
    <div class="status-success">
        <strong>✅ System Ready</strong><br>
        All components loaded successfully!
    </div>
    """, unsafe_allow_html=True)

# Main application tabs
tab1, tab2, tab3, tab4 = st.tabs(["🎤 Analyze Audio", "📊 System Info", "🧪 Test Components", "📁 File Manager"])

# Tab 1: Main Audio Analysis
with tab1:
    st.subheader("🎵 Upload and Analyze Audio")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an audio file", 
        type=['wav', 'mp3', 'flac', 'm4a'],
        help="Upload WAV, MP3, FLAC, or M4A files (recommended: 2-10 seconds of clear speech)"
    )
    
    # Analysis options
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("⚙️ Analysis Options")
        show_probabilities = st.checkbox("Show all emotion probabilities", value=True)
        show_visualization = st.checkbox("Show probability chart", value=True)
        confidence_threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.1)
    
    with col1:
        if uploaded_file is not None:
            # Show audio player
            st.audio(uploaded_file, format='audio/wav')
            
            # File info
            st.info(f"📁 **File:** {uploaded_file.name} | **Size:** {uploaded_file.size} bytes")
            
            # Analyze button
            if st.button("🎯 Analyze Emotion", type="primary", use_container_width=True):
                
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    temp_path = tmp_file.name
                
                # Show progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    status_text.text("🔄 Processing audio file...")
                    progress_bar.progress(25)
                    
                    status_text.text("🔄 Extracting features...")
                    progress_bar.progress(50)
                    
                    status_text.text("🔄 Running emotion analysis...")
                    progress_bar.progress(75)
                    
                    # Get prediction
                    result = predictor.predict_single_audio(temp_path)
                    progress_bar.progress(100)
                    status_text.text("✅ Analysis complete!")
                    
                    if 'error' not in result:
                        # Clear progress indicators
                        progress_bar.empty()
                        status_text.empty()
                        
                        # Main result display
                        st.markdown(f"""
                        <div class="emotion-result">
                            <div class="emoji-display">{result['emoji']}</div>
                            <h2 style="color: #333; margin: 10px 0;">
                                {result['emotion'].title()}
                            </h2>
                            <h3 style="color: #666; margin: 10px 0;">
                                Confidence: {result['confidence']:.1%}
                            </h3>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Confidence check
                        if result['confidence'] < confidence_threshold:
                            st.warning(f"⚠️ Low confidence result ({result['confidence']:.1%}). Consider using clearer audio.")
                        
                        # Show all probabilities
                        if show_probabilities:
                            st.subheader("📊 All Emotion Probabilities")
                            
                            # Create probability dataframe
                            prob_data = []
                            for emotion, prob in result['all_probabilities'].items():
                                emoji = predictor.emoji_mapper.get_emoji(emotion)
                                prob_data.append({
                                    'Emotion': emotion.title(),
                                    'Emoji': emoji,
                                    'Probability': prob,
                                    'Percentage': f"{prob:.1%}"
                                })
                            
                            df = pd.DataFrame(prob_data)
                            df = df.sort_values('Probability', ascending=False)
                            
                            # Show as progress bars
                            for _, row in df.iterrows():
                                col_emoji, col_progress = st.columns([1, 4])
                                with col_emoji:
                                    st.write(f"{row['Emoji']} {row['Emotion']}")
                                with col_progress:
                                    st.progress(row['Probability'], text=row['Percentage'])
                        
                        # Visualization
                        if show_visualization:
                            st.subheader("📈 Emotion Probability Chart")
                            
                            # Create bar chart
                            emotions = list(result['all_probabilities'].keys())
                            probabilities = list(result['all_probabilities'].values())
                            emojis = [predictor.emoji_mapper.get_emoji(e) for e in emotions]
                            
                            fig = px.bar(
                                x=probabilities,
                                y=[f"{emoji} {emotion.title()}" for emoji, emotion in zip(emojis, emotions)],
                                orientation='h',
                                title="Emotion Recognition Results",
                                labels={'x': 'Probability', 'y': 'Emotions'},
                                color=probabilities,
                                color_continuous_scale='viridis'
                            )
                            fig.update_layout(height=400)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Save results option
                        if st.button("💾 Save Results"):
                            results_data = {
                                'file_name': uploaded_file.name,
                                'predicted_emotion': result['emotion'],
                                'confidence': result['confidence'],
                                'all_probabilities': result['all_probabilities']
                            }
                            st.download_button(
                                label="📥 Download Results (JSON)",
                                data=str(results_data),
                                file_name=f"emotion_results_{uploaded_file.name}.json",
                                mime="application/json"
                            )
                    
                    else:
                        progress_bar.empty()
                        status_text.empty()
                        st.error(f"❌ Analysis failed: {result['error']}")
                
                except Exception as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.error(f"❌ Unexpected error: {str(e)}")
                
                finally:
                    # Clean up temporary file
                    try:
                        os.unlink(temp_path)
                    except:
                        pass

# Tab 2: System Information
with tab2:
    st.subheader("🔍 System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**🤖 Model Information**")
        if predictor:
            st.write(f"✅ Model loaded successfully")
            st.write(f"📊 Supported emotions: {len(predictor.emotion_labels)}")
            st.write(f"🎭 Emotion labels: {', '.join(predictor.emotion_labels)}")
            
            # Model architecture info
            if hasattr(predictor.model, 'summary'):
                st.write("**🏗️ Model Architecture**")
                model_info = []
                predictor.model.summary(print_fn=lambda x: model_info.append(x))
                st.text('\n'.join(model_info[:10]))  # Show first 10 lines
    
    with col2:
        st.write("**📁 File Status**")
        for component, exists in status.items():
            status_icon = "✅" if exists else "❌"
            file_path = {
                "model_file": "models/best_emotion_model.h5",
                "scaler_file": "models/scalar.pkl", 
                "emoji_mapping": "utils/emoji_mapping.py",
                "preprocessing": "models/preprocessing.py"
            }.get(component, "Unknown")
            
            st.write(f"{status_icon} **{component.replace('_', ' ').title()}**")
            st.write(f"   📍 {file_path}")
            if exists:
                try:
                    size = os.path.getsize(file_path)
                    st.write(f"   📏 {size:,} bytes")
                except:
                    pass
    
    # Emoji mapping test
    st.subheader("🎭 Emoji Mapping Test")
    if predictor:
        col1, col2, col3 = st.columns(3)
        for i, emotion in enumerate(predictor.emotion_labels):
            emoji = predictor.emoji_mapper.get_emoji(emotion)
            with [col1, col2, col3][i % 3]:
                st.write(f"{emoji} {emotion.title()}")

# Tab 3: Test Components
with tab3:
    st.subheader("🧪 Component Testing")
    
    # Test buttons
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🧪 Test Emoji Mapping"):
            try:
                from utils.emoji_mapping import EmotionEmojiMapper
                mapper = EmotionEmojiMapper()
                st.success("✅ Emoji mapping working!")
                st.write("Sample mappings:")
                for emotion in ['happy', 'sad', 'angry']:
                    if emotion in mapper.emotion_to_emoji:
                        st.write(f"{mapper.get_emoji(emotion)} {emotion}")
            except Exception as e:
                st.error(f"❌ Emoji mapping failed: {e}")
    
    with col2:
        if st.button("🧪 Test Feature Extraction"):
            st.info("Upload an audio file in the main tab to test feature extraction")
    
    with col3:
        if st.button("🧪 Test Model Loading"):
            if predictor:
                st.success("✅ Model already loaded successfully!")
                st.write(f"Input shape: {predictor.model.input_shape}")
                st.write(f"Output shape: {predictor.model.output_shape}")
            else:
                st.error("❌ Model not loaded")

# Tab 4: File Manager
with tab4:
    st.subheader("📁 File Manager")
    
    # Show project structure
    st.write("**📂 Project Structure**")
    
    def show_directory_tree(path, prefix="", max_depth=3, current_depth=0):
        if current_depth >= max_depth:
            return
        
        items = []
        try:
            for item in sorted(os.listdir(path)):
                if not item.startswith('.'):
                    items.append(item)
        except PermissionError:
            return
        
        for i, item in enumerate(items):
            item_path = os.path.join(path, item)
            is_last = i == len(items) - 1
            current_prefix = "└── " if is_last else "├── "
            
            if os.path.isdir(item_path):
                st.write(f"{prefix}{current_prefix}📁 {item}/")
                next_prefix = prefix + ("    " if is_last else "│   ")
                show_directory_tree(item_path, next_prefix, max_depth, current_depth + 1)
            else:
                # File size
                try:
                    size = os.path.getsize(item_path)
                    size_str = f" ({size:,} bytes)" if size < 1024*1024 else f" ({size/(1024*1024):.1f} MB)"
                except:
                    size_str = ""
                
                # File icon based on extension
                ext = os.path.splitext(item)[1].lower()
                icon = {
                    '.py': '🐍', '.h5': '🤖', '.pkl': '📦', 
                    '.wav': '🎵', '.mp3': '🎵', '.txt': '📄',
                    '.json': '📋', '.png': '🖼️'
                }.get(ext, '📄')
                
                st.write(f"{prefix}{current_prefix}{icon} {item}{size_str}")
    
    show_directory_tree(".", max_depth=3)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>🎤 Speech Emotion Recognition System | Built with Streamlit & TensorFlow</p>
    <p>💡 Tip: For best results, use clear audio with single speaker and good quality</p>
</div>
""", unsafe_allow_html=True)