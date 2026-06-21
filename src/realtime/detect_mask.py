import cv2
import numpy as np
import os
import csv
from datetime import datetime
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================
model = load_model("models/mask_detector.h5")

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# CSV SETUP
# =========================
csv_file = "mask_log.csv"

if not os.path.exists(csv_file):
    with open(csv_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Time", "Status", "Confidence"])

def log_to_csv(status, confidence):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    with open(csv_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([date, time, status, round(confidence, 2)])

# =========================
# CAMERA START
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("Camera started... Press Q to exit")

# =========================
# LIVE LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:

        # =========================
        # SAFE FACE CROP
        # =========================
        padding = 20

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame.shape[1], x + w + padding)
        y2 = min(frame.shape[0], y + h + padding)

        face = frame[y1:y2, x1:x2]

        if face.shape[0] == 0 or face.shape[1] == 0:
            continue

        # =========================
        # PREPROCESS
        # =========================
        face = cv2.resize(face, (224, 224))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)

        # =========================
        # PREDICTION
        # =========================
        prediction = model.predict(face, verbose=0)

        mask_prob = prediction[0][0]
        no_mask_prob = prediction[0][1]

        # =========================
        # DECISION LOGIC
        # =========================
        if mask_prob >= no_mask_prob:
            status = "MASK"
            confidence = mask_prob
            text = f"MASK {mask_prob:.2f}"
            color = (0, 255, 0)
        else:
            status = "NO MASK"
            confidence = no_mask_prob
            text = f"NO MASK {no_mask_prob:.2f}"
            color = (0, 0, 255)

        # =========================
        # SAVE TO CSV (SAFE - NO SPAM)
        # =========================
        if confidence > 0.80:
            log_to_csv(status, confidence)

        # =========================
        # DRAW BOX
        # =========================
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # =========================
    # SHOW OUTPUT
    # =========================
    cv2.imshow("Face Mask Detection", frame)

    # EXIT
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEAN EXIT
# =========================
cap.release()
cv2.destroyAllWindows()