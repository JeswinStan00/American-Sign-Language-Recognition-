import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time

# Load your trained model
model = load_model("asl_model.keras")

# ASL labels
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space", "delete", "nothing"]

# Settings
FONT = cv2.FONT_HERSHEY_SIMPLEX
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
CONFIDENCE_THRESHOLD = 0.7
IMG_SIZE = 64
PREDICTION_INTERVAL = 0.2  # seconds

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("q")

# ROI coordinates
x, y, w, h = 100, 100, 224, 224
last_pred_time = 0
current_prediction = "..."

# Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    roi = frame[y:y+h, x:x+w]

    # Predict every PREDICTION_INTERVAL seconds
    if time.time() - last_pred_time > PREDICTION_INTERVAL:
        # Convert BGR to RGB
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        roi_resized = cv2.resize(roi_rgb, (IMG_SIZE, IMG_SIZE))
        roi_normalized = roi_resized / 255.0
        roi_input = np.expand_dims(roi_normalized, axis=0)

        prediction = model.predict(roi_input, verbose=0)
        class_idx = np.argmax(prediction)
        confidence = prediction[0][class_idx]

        if confidence > CONFIDENCE_THRESHOLD:
            current_prediction = labels[class_idx]
        else:
            current_prediction = "No sign detected"

        last_pred_time = time.time()

    # Draw rectangle and display prediction
    cv2.rectangle(frame, (x, y), (x+w, y+h), BOX_COLOR, 2)
    cv2.putText(frame, f"Predicted: {current_prediction}", (x, y-10),
                FONT, 0.8, TEXT_COLOR, 2)

    cv2.imshow("ASL Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

q