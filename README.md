# Identification of Parkinson's Disease Based on Hand Tremor from Videos

## Overview
This project presents a non-invasive AI-based system for detecting and classifying Parkinson's disease hand tremors from smartphone videos. Instead of wearable sensors, the system analyzes hand movements captured in video recordings using computer vision and deep learning techniques. It extracts motion-based features from hand landmarks and classifies tremor severity into five intensity levels using a CNN-LSTM architecture. The project also includes a Flutter mobile application integrated with a Flask server for real-time inference.

## Methodology
The complete pipeline consists of the following stages:
- Video Preprocessing: Standardize video length and frame rate.
- Hand Landmark Detection: Extract 21 hand landmarks from each frame using MediaPipe.
- Feature Extraction: Compute Euclidean Distance and Motion Direction Change (MDC) between landmarks within a sliding window, followed by - Discrete Cosine Transform (DCT) to capture frequency-domain motion characteristics.
- Classification: Feed the extracted features into a CNN-LSTM model to learn both spatial and temporal patterns of hand tremors.
- Deployment: A Flutter application records videos and sends them to a Flask server, where the trained model predicts tremor severity and returns the result to the mobile application.

## Workflow
![Alt Text](https://github.com/vijayrih/parkinsons-hand-tremor-detection/blob/main/Screenshots/workflow.png)

## Model Architecture
The proposed deep learning model combines the strengths of Convolutional Neural Networks (CNNs) and Long Short-Term Memory (LSTM) networks.
- Three 1D Convolution layers for spatial feature learning
- Max Pooling and Dropout for regularization
- Two-layer LSTM for temporal sequence modeling
- Fully Connected layer with Softmax classifier
- Trained using Cross-Entropy Loss and the Adam optimizer.

![Alt Text](https://github.com/vijayrih/parkinsons-hand-tremor-detection/blob/main/Screenshots/Model.png)

## Dataset
The project uses a publicly available smartphone-based hand tremor dataset containing 60 Full-HD (1080p, 60 FPS) videos recorded from two participants performing both resting and postural tremors. Videos were captured at 50 cm, 75 cm, and 100 cm from the camera, with tremor amplitudes categorized into five severity levels (0–4) based on clinical tremor scales. Ground-truth amplitudes were validated using ruler measurements, making the dataset suitable for evaluating computer vision-based tremor detection systems.

## Results
The CNN-LSTM model was evaluated using 5-fold cross-validation.

|Metric	| Score|
|-------|------|
|Accuracy|	83.33%|
|Precision|	78.89%|
|Recall|	    83.33%|
|F1 Score|	79.22%|

The model achieved its best performance using a batch size of 5 and demonstrated reliable classification across different tremor severity levels.

### Confusion matrix
From the confusion matrix, it can be observed that the model has successfully classified all of the instances correctly. The model shows strong performance in distinguishing between different levels of tremor severity, which is crucial for accurate hand tremor detection and classification.

![Alt Text](https://github.com/vijayrih/parkinsons-hand-tremor-detection/blob/main/Screenshots/Confusion%20matrix.png)

## Technologies Used
- Python
- PyTorch
- OpenCV
- MediaPipe
- NumPy
- SciPy
- Scikit-learn
- Flask
- Flutter

## Features
- Video-based, contactless tremor assessment
- MediaPipe hand landmark extraction
- Custom motion feature engineering using Euclidean Distance, MDC, and DCT
- CNN-LSTM deep learning classifier
- Flutter mobile application for video capture
- Flask API for real-time prediction
- End-to-end inference pipeline from video recording to tremor severity prediction


## Future Improvements
- Train on larger real-world Parkinson's disease datasets.
- Improve robustness under varying lighting and camera conditions.
- Optimize the model for on-device inference on smartphones.
- Extend the system to estimate continuous tremor amplitude instead of discrete severity classes.