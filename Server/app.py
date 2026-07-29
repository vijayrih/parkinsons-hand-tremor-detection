from flask import Flask, request, jsonify
import os
import cv2
import mediapipe as mp
import numpy as np
from scipy.fftpack import dct
import torch
import torch.nn as nn

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
model_path = 'model_v1.pth'
original_distance = 100

class CNNLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(CNNLSTM, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=input_size, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=512, out_channels=1024, kernel_size=3, padding=1),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        self.lstm = nn.LSTM(input_size=1024, hidden_size=hidden_size, num_layers=2, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        out = self.dropout(h_n[-1])
        out = self.fc(out)
        return out

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNNLSTM(input_size=168, hidden_size=256, num_classes=5)
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

def extract_features_from_video(video_path, original_distance):
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

    def detect_palm(frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                x_min = min([lm.x for lm in hand_landmarks.landmark])
                y_min = min([lm.y for lm in hand_landmarks.landmark])
                x_max = max([lm.x for lm in hand_landmarks.landmark])
                y_max = max([lm.y for lm in hand_landmarks.landmark])

                bbox = (x_min, y_min, x_max, y_max)
                return bbox, hand_landmarks
        return None, None

    def normalize_landmarks(landmarks, bbox):
        x_min, y_min, x_max, y_max = bbox
        normalized_landmarks = [((x - x_min) / (x_max - x_min), (y - y_min) / (y_max - y_min)) for x, y in landmarks]
        return normalized_landmarks
    
    def distance_scaling(distances, original_distance, reference_distance=100):
        scale = original_distance / reference_distance
        return [(x * scale, y * scale) for x, y in distances]
    
    def euclidean_distance(point1, point2):
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def calculate_angle(x, y):
        return np.arctan2(y, x)
    
    def calculate_angles(landmarks):
        return [calculate_angle(x, y) for x, y in landmarks]
    
    def detect_bounding_box(landmarks):
        x_min = min([x for x, y in landmarks])
        y_min = min([y for x, y in landmarks])
        x_max = max([x for x, y in landmarks])
        y_max = max([y for x, y in landmarks])
        return (x_min, y_min, x_max, y_max)
    
    def combined_normalization(landmarks, original_distance):
        scaled_landmarks = distance_scaling(landmarks, original_distance)
        bbox = detect_bounding_box(scaled_landmarks)
        normalized_landmarks = normalize_landmarks(scaled_landmarks, bbox)
        return normalized_landmarks

    landmarks_list = []
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    while cap.isOpened() and frame_count < 550:
        success, frame = cap.read()
        if not success:
            break

        height, width, _ = frame.shape
        scale_percent = 30
        new_width = int(width * scale_percent / 100)
        new_height = int(height * scale_percent / 100)
        dim = (new_width, new_height)
        frame = cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)

        frame_count += 1
        bbox, hand_landmarks = detect_palm(frame)
        if bbox and hand_landmarks:
            landmarks = [(lm.x, lm.y) for lm in hand_landmarks.landmark]
            normalized_landmarks = combined_normalization(landmarks, original_distance)
            landmarks_list.append(normalized_landmarks)

        if cv2.waitKey(5) & 0xFF == 27:
            print(f"Process interrupted at frame {frame_count}")
            break

    cap.release()
    cv2.destroyAllWindows()

    window_size = 5
    dc_values = []
    mdc_values = []

    for i in range(window_size - 1, len(landmarks_list)):
        reference_frame = landmarks_list[i]
        reference_angles = calculate_angles(landmarks_list[i])
        
        window_dc_values = []
        window_mdc_values = []
        for j in range(i - window_size + 1, i):
            comparison_frame = landmarks_list[j]
            current_angles = calculate_angles(landmarks_list[j])
            dist_frame = []
            mdc_frame = []
            for k in range(len(reference_frame)):
                single_frame_distance = euclidean_distance(reference_frame[k], comparison_frame[k])
                single_frame_mdc = abs(reference_angles[k] - current_angles[k])
                dist_frame.append(single_frame_distance)
                mdc_frame.append(single_frame_mdc)
            window_dc_values.append(dist_frame)
            window_mdc_values.append(mdc_frame)
        dc_values.append(window_dc_values)
        mdc_values.append(window_mdc_values)
        
    mdc_dct = [dct(mdc, type=2, norm='ortho') for mdc in mdc_values]
            
    return dc_values, mdc_dct

def predict_video(video_path, original_distance, model):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dc_values, mdc_dct = extract_features_from_video(video_path, original_distance)

    dc_values = np.array(dc_values)
    mdc_dct = np.array(mdc_dct)

    dc_values = torch.tensor(dc_values, dtype=torch.float32)
    mdc_dct = torch.tensor(mdc_dct, dtype=torch.float32)

    combined_features = torch.cat((dc_values, mdc_dct), dim=2)
    combined_features = combined_features.view(combined_features.size(0), -1)
    combined_features = combined_features.transpose(0, 1)
    combined_features = combined_features.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(combined_features)
        _, prediction = torch.max(output.data, 1)

    return prediction.item()

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        prediction = predict_video(filepath, original_distance, model)
        return jsonify({'result': {'prediction': prediction}})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)