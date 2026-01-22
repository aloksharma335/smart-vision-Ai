"""
imagenet_classes.py
Provides get_imagenet_class_name(class_id) -> human readable name.
Uses torchvision weights metadata when available; falls back to generic names.
"""

import streamlit as st
from typing import List

try:
    from torchvision.models import ResNet50_Weights
    IMAGENET_CATEGORIES: List[str] = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
except Exception:
    # Fallback: generic names to avoid KeyError; keeps length 1000
    IMAGENET_CATEGORIES = [f"class_{i}" for i in range(1000)]

def get_imagenet_class_name(class_id: int) -> str:
    """
    Return the ImageNet class name for a given class_id (0-999).
    """
    idx = int(class_id)
    if 0 <= idx < len(IMAGENET_CATEGORIES):
        return IMAGENET_CATEGORIES[idx].title()
    return f"Unknown Class {idx}"
col1, col2 = st.columns(2)
with col2:
        st.markdown("### 📊 Results")
        
        if st.session_state.get('class_result'):
            top_classes, top_probs = st.session_state['class_result']
            top_class_id = int(top_classes[0])
            top_class_name = get_imagenet_class_name(top_class_id)
            top_confidence = float(top_probs[0]) * 100
            
            # DEBUG INFO
            st.info(f"📊 DEBUG: Class ID {top_class_id} = {top_class_name} ({top_confidence:.2f}%)")
            
            # Main prediction card
            st.markdown(f"""
            <div class="prediction-card">
                <div class="class-name">{top_class_name}</div>
                <div class="confidence-high">{top_confidence:.1f}%</div>
                <div style='font-size: 1rem; opacity: 0.9;'>Confidence Score</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Metrics
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.markdown(f"""
                <div class="metric-box">
                    <div style='font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;'>Model Used</div>
                    <div style='font-size: 1.3rem; font-weight: bold; color: #667eea;'>{st.session_state.get('class_model', 'Unknown')}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_m2:
                st.markdown(f"""
                <div class="metric-box">
                    <div style='font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;'>Inference Time</div>
                    <div style='font-size: 1.3rem; font-weight: bold; color: #667eea;'>{st.session_state['class_time']:.0f}ms</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_m3:
                st.markdown(f"""
                <div class="metric-box">
                    <div style='font-size: 0.9rem; color: #666; margin-bottom: 0.5rem;'>Top-1 Accuracy</div>
                    <div style='font-size: 1.3rem; font-weight: bold; color: #667eea;'>{top_confidence:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Top 5 predictions
            st.markdown('<div class="top-predictions">', unsafe_allow_html=True)
            st.markdown("### 🏆 Top 5 Predictions")
            
            for rank, (class_id, prob) in enumerate(zip(top_classes, top_probs), 1):
                class_name = get_imagenet_class_name(int(class_id))
                confidence = float(prob) * 100
                
                col_rank, col_name, col_prob = st.columns([0.5, 2, 1])
                with col_rank:
                    st.markdown(f"<div class='prediction-rank'>#{rank}</div>", unsafe_allow_html=True)
                with col_name:
                    st.progress(float(prob), text=f"{class_name}")
                with col_prob:
                    st.markdown(f"<div class='prediction-percent'>{confidence:.2f}%</div>", unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("👆 Upload an image and click 'Classify Image' to see results")