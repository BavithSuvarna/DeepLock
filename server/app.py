import os
import io
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from flask import Flask, request, jsonify
from PIL import Image
from flask_cors import CORS
import librosa
import numpy as np
import cv2

# ================= Device Setup =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= Flask App =================
app = Flask(__name__)
CORS(app)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================================================
# 1️⃣ CRNN Audio Model
# =========================================================
class CRNNWithAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        attn_weights = torch.softmax(self.attn(x), dim=1)  # (B, T, 1)
        context = torch.sum(attn_weights * x, dim=1)       # (B, 2H)
        return context

class CRNN(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=128, num_layers=2, num_classes=1):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2))
        )

        self.gru = nn.GRU(
            input_size=(input_dim // 4) * 64,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.attention = CRNNWithAttention(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
            nn.Sigmoid()
        )

    def forward(self, x):  # x: (B, 1, 64, T)
        x = self.cnn(x)     # -> (B, 64, 16, T/4)
        x = x.permute(0, 3, 1, 2)  # -> (B, T/4, 64, 16)
        B, T, C, H = x.shape
        x = x.reshape(B, T, C * H)
        x, _ = self.gru(x)
        x = self.attention(x)
        return self.classifier(x)

# =========================================================
# 2️⃣ DeepFake Image Model
# =========================================================
class DeepFakeDetector(nn.Module):
    def __init__(self):
        super(DeepFakeDetector, self).__init__()
        self.base_model = models.inception_v3(pretrained=False, aux_logits=False)
        num_ftrs = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(num_ftrs, 2)

    def forward(self, x):
        return self.base_model(x)

image_model = DeepFakeDetector().to(DEVICE)
image_model.load_state_dict(torch.load("models/deepfake_detector_finetuned.pth", map_location=DEVICE))
image_model.eval()

image_transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# =========================================================
# 3️⃣ Signature Model
# =========================================================
signature_model = models.resnet18(pretrained=False)
num_ftrs = signature_model.fc.in_features
signature_model.fc = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(num_ftrs, 2)
)

state_dict = torch.load("models/signature_model.pth", map_location=DEVICE)
new_state_dict = {}
for k, v in state_dict.items():
    if k.startswith("model."):
        new_state_dict[k[len("model."):]] = v
    else:
        new_state_dict[k] = v

signature_model.load_state_dict(new_state_dict)
signature_model.to(DEVICE)
signature_model.eval()

signature_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =========================================================
# 4️⃣ Audio Model Load
# =========================================================
SR = 16000
N_MELS = 64
FMAX = 8000
MAX_LEN = 400
MODEL_PATH = r"models\final_best_model_real_kannada_hindi_finetuned.pth"

crnn_model = CRNN(input_dim=64, hidden_dim=128, num_layers=2).to(DEVICE)
crnn_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
crnn_model.eval()

def extract_log_mel(audio_path, sr=SR, n_mels=N_MELS, fmax=FMAX, max_len=MAX_LEN):
    y, _ = librosa.load(audio_path, sr=sr)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=fmax)
    log_mel = librosa.power_to_db(mel_spec)
    if log_mel.shape[1] < max_len:
        pad_width = max_len - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_width)), mode='constant')
    else:
        log_mel = log_mel[:, :max_len]
    return log_mel

# =========================================================
# 5️⃣ Video Model Integration
# =========================================================
video_model_path = os.path.join("models", "best_deepfake_model.pth")
video_model = models.resnet18(weights=None)
video_model.fc = nn.Linear(video_model.fc.in_features, 2)
video_model.load_state_dict(torch.load(video_model_path, map_location=DEVICE))
video_model.to(DEVICE)
video_model.eval()

video_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def extract_key_frames(video_path, num_frames=12):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return []
    frame_indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)
            frames.append(video_transform(image))
    cap.release()
    return frames

def predict_video(video_path, num_frames=12):
    frames = extract_key_frames(video_path, num_frames=num_frames)
    if not frames:
        return "Error", 0.0
    input_batch = torch.stack(frames).to(DEVICE)
    with torch.no_grad():
        outputs = video_model(input_batch)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        fake_scores = probs[:, 1].cpu().numpy()
    avg_fake_score = float(fake_scores.mean())
    confidence = avg_fake_score * 100
    label = "Fake" if confidence > 50 else "Real"
    return label, round(confidence, 2)

# =========================================================
# Prediction Wrappers
# =========================================================
def predict_audio(file_path):
    log_mel = extract_log_mel(file_path)
    tensor = torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = crnn_model(tensor)
        prob = output.item()
        label = "Fake" if prob >= 0.5 else "Real"
        confidence = prob * 100 if prob >= 0.5 else (1 - prob) * 100
    return label, round(confidence, 2)

def predict_image(file_path):
    image = Image.open(file_path).convert("RGB")
    tensor = image_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = image_model(tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)
    labels = ["Fake", "Real"]
    return labels[pred.item()], round(float(confidence.item() * 100), 2)

def predict_signature(file_path):
    image = Image.open(file_path).convert("RGB")
    tensor = signature_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = signature_model(tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)
    labels = ["Forged", "Real"]
    return labels[pred.item()], round(float(confidence.item() * 100), 2)

# =========================================================
# API Route
# =========================================================
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    if "type" not in request.form:
        return jsonify({"error": "Please provide type=image, signature, audio, or video"}), 400

    file = request.files["file"]
    input_type = request.form["type"].lower()
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    try:
        if input_type == "image":
            label, confidence = predict_image(file_path)
            task_name = "DeepFake Image Detection"
        elif input_type == "signature":
            label, confidence = predict_signature(file_path)
            task_name = "Signature Verification"
        elif input_type == "audio":
            label, confidence = predict_audio(file_path)
            task_name = "DeepFake Audio Detection"
        elif input_type == "video":
            label, confidence = predict_video(file_path)
            task_name = "DeepFake Video Detection"
        else:
            return jsonify({"error": "Invalid type. Must be 'image', 'signature', 'audio', or 'video'"}), 400

        os.remove(file_path)
        return jsonify({
            "task": task_name,
            "label": label,
            "confidence": confidence
        })
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({"error": str(e)}), 500

# =========================================================
# Run App
# =========================================================
if __name__ == "__main__":
    app.run(debug=True)
