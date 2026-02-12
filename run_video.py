import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ================== CONFIG ==================
MODEL_PATH = r"C:\Users\yaray\Downloads\cctv_human_detector.keras"
VIDEO_PATH = r"C:\Users\yaray\Downloads\demo.mp4"  

IMG_SIZE   = (224, 224)
THRESHOLD  = 0.5  # prob >= THRESHOLD -> HUMAN

# ================== LOAD MODEL ==================
print("[INFO] Loading model...")
model = keras.models.load_model(MODEL_PATH, compile=False)
print("[INFO] Model loaded.")

# ================== HOG PERSON DETECTOR ==================
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
print("[INFO] HOG person detector ready.")

def classify_crop(bgr_crop):
    """
    bgr_crop: HxWx3 (BGR from OpenCV)
    returns probability that this crop contains a human.
    """
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE)
    x = resized.astype("float32")
    x = np.expand_dims(x, axis=0)  # (1, 224, 224, 3)
    prob = model.predict(x, verbose=0)[0, 0]
    return float(prob)

def run_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[ERROR] Could not open video:", video_path)
        return

    print("[INFO] Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # end of video

        # detect possible people (classical HOG)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects, weights = hog.detectMultiScale(
            gray,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05
        )

        any_human = False

        for (x, y, w, h), w_conf in zip(rects, weights):
            if w <= 0 or h <= 0:
                continue

            crop = frame[y:y+h, x:x+w]
            if crop.size == 0:
                continue

            prob = classify_crop(crop)

            if prob >= THRESHOLD:
                any_human = True
                color = (0, 255, 0)  # green
                label = f"HUMAN ({prob:.2f})"
            else:
                color = (0, 0, 255)  # red
                label = f"NO HUMAN ({prob:.2f})"

            # draw box & label around that detection only
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # big label on top-left for whole frame
        if any_human:
            big_text  = "HUMAN PRESENT"
            big_color = (0, 255, 0)
        else:
            big_text  = "NO HUMAN"
            big_color = (0, 0, 255)

        cv2.putText(
            frame,
            big_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            big_color,
            3
        )

        cv2.imshow("CCTV Human Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    run_video(VIDEO_PATH)
