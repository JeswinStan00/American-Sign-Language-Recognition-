import cv2
import numpy as np
import tensorflow as tf
import time
import os

# Load the trained ASL model
MODEL_PATH = 'asl_model.keras'
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file '{MODEL_PATH}' not found.")
    exit()

print("Loading ASL model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# ASL labels
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["nothing", "space"]

# Settings
FONT = cv2.FONT_HERSHEY_SIMPLEX
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
CONFIDENCE_COLOR = (255, 255, 0)
IMG_SIZE = 64
CONFIDENCE_THRESHOLD = 0.3
PREDICTION_INTERVAL = 0.2  # seconds

# Helper functions
def preprocess_image(image):
    """Resize to 64x64, normalize, add batch dimension"""
    resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype('float32') / 255.0
    return np.expand_dims(normalized, axis=0)

def detect_hand_presence(roi):
    """Check if a hand is likely present"""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    std_brightness = np.std(gray)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
    return (std_brightness > 15 and 30 < mean_brightness < 220 and edge_density > 0.02)

def predict_asl(roi):
    """Predict ASL label and confidence"""
    if not detect_hand_presence(roi):
        return "no hand", 0.0

    # Convert BGR to RGB for model
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    processed_image = preprocess_image(roi_rgb)
    predictions = model.predict(processed_image, verbose=0)
    confidence = np.max(predictions)
    class_idx = np.argmax(predictions)
    if confidence >= CONFIDENCE_THRESHOLD:
        return labels[class_idx], confidence
    else:
        return f"{labels[class_idx]}?", confidence

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("ASL Recognition started.")
last_pred_time = 0
current_prediction = "..."
current_confidence = 0.0

# ROI coordinates
x, y, w, h = 100, 100, 224, 224

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    roi = frame[y:y+h, x:x+w]

    # Predict every PREDICTION_INTERVAL seconds
    if time.time() - last_pred_time > PREDICTION_INTERVAL:
        current_prediction, current_confidence = predict_asl(roi)
        last_pred_time = time.time()

    # Draw rectangle and prediction
    if current_prediction == "no hand":
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
        pred_text = "Place hand in box"
        conf_text = ""
    else:
        cv2.rectangle(frame, (x, y), (x+w, y+h), BOX_COLOR, 2)
        pred_text = f"Predicted: {current_prediction}"
        conf_text = f"Confidence: {current_confidence:.2f}"

    cv2.putText(frame, pred_text, (x, y - 30), FONT, 0.7, TEXT_COLOR, 2)
    if conf_text:
        cv2.putText(frame, conf_text, (x, y - 10), FONT, 0.6, CONFIDENCE_COLOR, 2)

    # Instructions
    cv2.putText(frame, "Show ASL signs in the colored box", (10, 30), FONT, 0.6, TEXT_COLOR, 2)
    cv2.putText(frame, "", (10, 60), FONT, 0.6, TEXT_COLOR, 2)

    cv2.imshow("ASL Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("ASL Recognition stopped.")