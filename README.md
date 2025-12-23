# 🤟 Sign Language Interpreter (Updated)

A **real-time Sign Language Interpreter** built using **Computer Vision** and **Deep Learning** to recognize hand gestures and convert them into meaningful text. This project aims to improve accessibility and enable inclusive communication for the hearing- and speech-impaired community.

---

## 🚀 Latest Updates (v2.0)

* ✅ Added **prediction smoothing** using majority voting across frames to reduce flicker

* ✅ Implemented **confidence thresholding** to suppress low-confidence predictions

* ✅ Improved bounding-box safety with image boundary checks

* ✅ Added **FPS counter** for real-time performance monitoring

* ✅ Refactored code for modularity and easier gesture expansion

* ✅ Prepared hooks for **Text-to-Speech (TTS)** integration

* ✅ Improved real-time hand gesture recognition accuracy

* ✅ Integrated **hand landmark visualization** using CVZone (MediaPipe)

* ✅ Optimized image preprocessing with fixed-size white background normalization

* ✅ Enhanced model prediction using a trained **TensorFlow/Keras CNN model**

* ✅ Dynamic gesture labeling using an external `labels.txt` file

* ✅ Supports multiple gestures like *Hello, Bye, Okay, Great,* etc.

---

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Computer Vision:** OpenCV, CVZone
* **Hand Tracking:** MediaPipe (via CVZone)
* **Machine Learning:** TensorFlow, Keras
* **Model Type:** Convolutional Neural Network (CNN)

---

## ✋ Supported Gestures

| Label | Gesture    |
| ----- | ---------- |
| 1     | Hello      |
| 2     | Bye        |
| 3     | Yes        |
| 4     | No         |
| 5     | Thank You  |
| 6     | Okay       |
| 7     | I Love You |
| 8     | Welcome    |
| 9     | Sorry      |
| 10    | Great      |

---

## ⚙️ How It Works

1. Captures live video feed using a webcam
2. Detects the hand and extracts bounding box
3. Crops and resizes the hand image to a fixed 300×300 white background
4. Extracts hand landmarks for visualization
5. Passes the processed image to a trained CNN model
6. Applies confidence filtering and prediction smoothing
7. Displays predicted gesture label in real time
8. **Converts the predicted gesture into speech using Text-to-Speech (TTS)**

---

## 📂 Project Structure

```
Sign-Language-Interpreter/
│── Data/                  # Dataset images
│── keras_model.h5         # Trained CNN model
│── labels.txt             # Gesture labels
│── datacollection.py      # Dataset collection script
│── test.py                # Real-time gesture recognition
│── README.md              # Project documentation
```

---

## ▶️ How to Run

1. Clone the repository

```bash
git clone https://github.com/your-username/Sign-Language-Interpreter.git
```

2. Install dependencies

```bash
pip install opencv-python cvzone mediapipe tensorflow numpy
```

3. Run the real-time detection script

```bash
python test.py
```

---

## 📸 Demo Output

* Real-time bounding box around the hand
* Hand landmark visualization
* Gesture label displayed on the screen

---

## 🔊 Text-to-Speech (Gesture → Voice)

The system now supports **real-time voice output** for recognized gestures. Once a gesture is confidently predicted, it is converted into audible speech using a lightweight Text-to-Speech engine. To avoid repeated audio playback, speech is triggered only when the predicted gesture changes.

### 🧠 TTS Workflow

1. Gesture is recognized and stabilized using majority voting
2. Final label is checked against the previous spoken label
3. If the label is new, it is passed to the TTS engine
4. The engine speaks the gesture name aloud in real time

### 📦 TTS Dependency

```bash
pip install pyttsx3
```

This feature improves accessibility by enabling **hands-free and eyes-free communication**, making the system more inclusive.

---

## 🎯 Future Enhancements

* 🔊 Text-to-Speech conversion
* 📱 Mobile application integration
* 🤖 Sentence-level gesture recognition
* 🌐 Multi-language support

---

## 🙌 Conclusion

This project demonstrates the effective use of computer vision and deep learning for real-time sign language recognition. With improved accuracy and visual feedback, the system is scalable and suitable for real-world accessibility solutions.


