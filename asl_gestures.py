
# ip cam url
url = 'http://192.168.31.150:8080/video'
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# Load the trained ASL model
model = load_model("asl_mob.h5")

# Load MediaPipe Hands module
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Gesture class labels
gestures = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "DELETE", 5: "E", 6: "F", 7: "G",
    8: "H", 9: "I", 10: "J", 11: "K", 12: "L", 13: "M", 14: "N", 15: "NOTHING",
    16: "O", 17: "P", 18: "Q", 19: "R", 20: "S", 21: "SPACE", 22: "T",
    23: "U", 24: "V", 25: "W", 26: "X", 27: "Y", 28: "Z"
}

# Set input size expected by model
IMG_SIZE = 128

# Start IP camera
url = 'http://192.168.31.150:8080/video'
cap = cv2.VideoCapture(url)

with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Unable to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get bounding box around hand
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                x_min = int(min(x_coords) * w) - 20
                y_min = int(min(y_coords) * h) - 20
                x_max = int(max(x_coords) * w) + 20
                y_max = int(max(y_coords) * h) + 20

                # Clip to frame size
                x_min, y_min = max(0, x_min), max(0, y_min)
                x_max, y_max = min(w, x_max), min(h, y_max)

                # Extract ROI
                roi = frame[y_min:y_max, x_min:x_max]
                if roi.size == 0:
                    continue

                # Preprocess for model
                roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
                roi_normalized = roi_resized / 255.0
                roi_input = np.expand_dims(roi_normalized, axis=0)

                # Predict
                predictions = model.predict(roi_input)
                pred_index = np.argmax(predictions[0])
                confidence = predictions[0][pred_index]

                gesture_name = gestures.get(pred_index, "Unknown")

                # Draw box and label
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                label = f"{gesture_name} ({confidence*100:.1f}%)"
                cv2.putText(frame, label, (x_min, y_min - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

                # Draw hand landmarks (optional)
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Show result
        cv2.imshow("ASL Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
