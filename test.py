import cv2
import math
import time
import numpy as np
import pyttsx3
from collections import deque
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier


# ==============================
# Text-to-Speech Initialization
# ==============================
engine = pyttsx3.init()
engine.setProperty('rate', 160)
engine.setProperty('volume', 1.0)

last_word = ""
sentence = []
last_added_time = 0
WORD_COOLDOWN = 1.5   # seconds


# ==============================
# Camera Setup
# ==============================
cap = cv2.VideoCapture(0)


# ==============================
# Hand Detector & Classifier
# ==============================
detector = HandDetector(maxHands=1)
classifier = Classifier("keras_model.h5", "labels.txt")


# ==============================
# Parameters
# ==============================
offset = 20
imgSize = 300
confidence_threshold = 0.80
prediction_buffer = deque(maxlen=10)

labels = [
    "Invalid", "Hello", "Bye", "Yes", "No",
    "Thank you", "Okay", "I love you",
    "Welcome", "Sorry", "Great"
]

prev_time = 0


# ==============================
# Main Loop
# ==============================
while True:
    success, img = cap.read()
    imgOutput = img.copy()

    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(img.shape[1], x + w + offset)
        y2 = min(img.shape[0], y + h + offset)

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        imgCrop = img[y1:y2, x1:x2]

        aspectRatio = h / w

        try:
            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wCal + wGap] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hCal + hGap, :] = imgResize

            prediction, index = classifier.getPrediction(imgWhite, draw=False)
            confidence = prediction[index]

            if confidence > confidence_threshold:
                prediction_buffer.append(index)

        except:
            pass

        # ==============================
        # Majority Voting
        # ==============================
        if prediction_buffer:
            final_index = max(set(prediction_buffer), key=prediction_buffer.count)
            label = labels[final_index]

            current_time = time.time()

            # Add word to sentence (with cooldown)
            if (
                label != "Invalid"
                and label != last_word
                and (current_time - last_added_time) > WORD_COOLDOWN
            ):
                sentence.append(label)
                last_word = label
                last_added_time = current_time

            # UI: Current Gesture
            cv2.rectangle(imgOutput, (x1, y1 - 60), (x1 + 300, y1), (0, 255, 0), cv2.FILLED)
            cv2.putText(imgOutput, label, (x1 + 10, y1 - 15),
                        cv2.FONT_HERSHEY_COMPLEX, 1.5, (0, 0, 0), 2)

        cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 3)

    # ==============================
    # Display Sentence
    # ==============================
    sentence_text = " ".join(sentence)
    cv2.rectangle(imgOutput, (0, imgOutput.shape[0] - 80),
                  (imgOutput.shape[1], imgOutput.shape[0]), (0, 0, 0), cv2.FILLED)

    cv2.putText(imgOutput, f"Sentence: {sentence_text}",
                (10, imgOutput.shape[0] - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # ==============================
    # FPS Counter
    # ==============================
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time)) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(imgOutput, f"FPS: {fps}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Sign Language Interpreter v3.0 (Sentence + TTS)", imgOutput)

    # ==============================
    # Key Controls
    # ==============================
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and sentence:
        engine.say(sentence_text)
        engine.runAndWait()

    if key == ord('c'):
        sentence.clear()
        last_word = ""

    if key == 27:  # ESC
        break


cap.release()
cv2.destroyAllWindows()
