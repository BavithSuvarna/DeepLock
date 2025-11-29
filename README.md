# DeepLock

**DeepLock** is an advanced, AI-powered deepfake detection platform capable of identifying **fake images, videos, audio, and forged signatures** with high accuracy.  
It provides a **single, unified interface** where users can upload media for real-time analysis, while admins can monitor and manage predictions seamlessly.  
With its clean design and cutting-edge deep learning models, **DeepLock** delivers fast, reliable, and easy-to-understand results.

---

## Features

- **Multi-Modal Detection**  
  Detects deepfakes across:
  - **Images** – Identify manipulated or AI-generated images.
  - **Videos** – Analyze key frames to detect deepfake videos.
  - **Audio** – Spot synthetic or tampered voice recordings.
  - **Signatures** – Verify the authenticity of handwritten signatures.
- **Unified Interface**  
  A single upload form lets users select the type of media (image, audio, video, or signature) and receive instant predictions.
- **Real-Time Confidence Scores**  
  Displays prediction confidence in percentage for complete transparency.
- **Cross-Platform**  
  Works across browsers and devices with a responsive, user-friendly frontend.

---

## Tech Stack

- **Frontend**: React, HTML, CSS, JavaScript  
- **Backend**: Flask (Python) with PyTorch for deep learning inference  
- **Models**:
  - **Image**: InceptionV3 (finetuned for deepfake detection)
  - **Video**: ResNet18 with frame sampling
  - **Audio**: CRNN (Convolutional Recurrent Neural Network) with attention
  - **Signature**: ResNet18 (finetuned for signature verification)
<!--- **Hosting**:
  - Frontend – Vercel
  - Backend – Render / AWS / any Python-compatible host
-->
---

<!-- 
## Live Demo

🔗 [https://deepolock.vercel.app](https://deepolock.vercel.app) *(Replace with your actual live link if hosted)*

---

## Preview

| Image Detection | Audio Detection |
|-----------------|------------------|
| ![Image Detection](public/ImageDetection.png) | ![Audio Detection](public/AudioDetection.png) |

| Video Detection | Signature Verification |
|-----------------|-------------------------|
| ![Video Detection](public/VideoDetection.png) | ![Signature Verification](public/SignatureDetection.png) |

*(Replace image paths with actual screenshots from your project)*
-->

## Setup Instructions

1. **Clone the repository**  
   ```bash
   git clone https://github.com/<your-username>/DeepLock.git
   ```

2. **Navigate into the project directory**  
   ```bash
   cd DeepLock
   ```

3. **Install frontend dependencies**  
   ```bash
   cd client
   npm install
   ```

4. **Start the application**  
   - **Backend (Flask)**:
     ```bash
     cd server
     python app.py
     ```
   - **Frontend (React)**:
     ```bash
     cd ../client
     npm start
     ```

5. **Visit the application**  
   Open your browser and go to:  
   👉 [https://localhost:3000](https://localhost:3000)

---

### 🚀 DeepLock – *Secure Your Digital World*  
Detect fakes before they deceive.
