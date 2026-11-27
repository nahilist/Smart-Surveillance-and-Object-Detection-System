# Smart Surveillance & Object Detection System — Wiki

Welcome to the official engineering documentation for the **AI-Powered Smart Surveillance and Object Detection System**.

- **Live Web Application:** https://smart-surveillance-and-object-detection-system-64.streamlit.app/
- **Source Repository:** https://github.com/nahilist/Smart-Surveillance-and-Object-Detection-System

---

## Executive Summary

This project is an end-to-end, modular Computer Vision platform implemented in Python (`3.12+`) that unifies classical image processing, statistical feature extraction, deep-learning object detection, motion estimation, multi-object tracking, optical character recognition (OCR), and interactive visualization.

Every capability is encapsulated in a standalone, testable module (`modules/m1_*` through `modules/m9_*`) and exposed through three interfaces:
1. **Interactive Web Dashboard (`app.py`)**: Deployed on Streamlit Community Cloud with lazy model loading, `@st.cache_data` caching, custom media uploaders, and live parameter controls.
2. **Unified CLI Pipeline (`main.py`)**: Runs all 9 modules sequentially on sample or custom media, plus an interactive `--menu` mode for live demonstrations.
3. **Standalone Module Entrypoints**: Each `modules/m*.py` file can be executed directly for isolated unit testing and viva walkthroughs.

---

## Wiki Navigation

| Page | Description |
|------|-------------|
| [[Architecture and Design\|Architecture-and-Design]] | System data flow, design patterns, caching strategy, and module contracts |
| [[Module Reference\|Module-Reference]] | Function signatures, parameters, return schemas, and CLI usage |
| [[Algorithm Deep Dive and Viva Guide\|Algorithm-Deep-Dive-and-Viva-Guide]] | Theoretical foundations, pipeline mechanics, and viva Q&A |
| [[Deployment and Operations\|Deployment-and-Operations]] | Local setup with `uv`, Streamlit Cloud provisioning, and troubleshooting |
