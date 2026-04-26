"""
detect.py
---------
Real-time drowsiness detection using your webcam.

This is the MAIN script — it:
1. Opens your webcam
2. Detects your face using Haar Cascade
3. Crops out the eye region
4. Passes it through the trained CNN
5. Tracks how many consecutive frames your eyes are closed
6. Triggers an alert if you've been drowsy too long

Run:
    python detect.py
    python detect.py --video path/to/video.mp4   (use video file instead)

Press 'Q' to quit.
"""

import cv2
import numpy as np
import tensorflow as tf
import argparse
import time
import os

import config


def load_model():
    """Load the trained CNN model."""
    if not os.path.exists(config.MODEL_PATH):
        print(f"[ERROR] Model not found at {config.MODEL_PATH}")
        print("  → Run: python train.py first")
        exit(1)
    return tf.keras.models.load_model(config.MODEL_PATH)


def play_alarm():
    """
    Play alarm sound if pygame is available and alarm.wav exists.
    Fails silently if not — doesn't crash the program.
    """
    try:
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        if os.path.exists(config.ALARM_SOUND):
            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.load(config.ALARM_SOUND)
                pygame.mixer.music.play()
    except Exception:
        pass  # Alarm is optional — detection still works without it


def preprocess_eye(eye_img):
    """
    Prepare an eye crop for the CNN:
    resize → grayscale → normalize → add batch + channel dims
    """
    eye_img = cv2.resize(eye_img, config.IMG_SIZE)
    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    eye_img = eye_img / 255.0
    eye_img = np.expand_dims(eye_img, axis=-1)   # (64, 64, 1)
    eye_img = np.expand_dims(eye_img, axis=0)    # (1, 64, 64, 1)
    return eye_img


def draw_status(frame, closed_frames, is_alert):
    """Draw status text and alert box on the video frame."""
    h, w = frame.shape[:2]

    # Status text
    if is_alert:
        color = (0, 0, 255)     # Red for alert
        status = "⚠ DROWSINESS ALERT!"
        cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 180), -1)
    else:
        color = (0, 200, 0)     # Green for normal
        status = "✓ ALERT"

    cv2.putText(frame, status, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # Frame counter
    cv2.putText(frame,
                f"Closed frames: {closed_frames}/{config.CLOSED_FRAME_THRESHOLD}",
                (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame


def main(video_source=0):
    print("=" * 50)
    print("  DrowsyGuard — Real-time Detection")
    print("  Press Q to quit")
    print("=" * 50)

    # Load model and cascades
    model        = load_model()
    face_cascade = cv2.CascadeClassifier(config.FACE_CASCADE)
    eye_cascade  = cv2.CascadeClassifier(config.EYE_CASCADE)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera/video!")
        return

    closed_frames = 0    # Counter: consecutive frames with closed eyes
    is_alert      = False

    print(f"\n🎥 Camera open. Alert threshold: {config.CLOSED_FRAME_THRESHOLD} frames\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # --- Detect Face ---
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        eyes_detected = False

        for (fx, fy, fw, fh) in faces:
            # Draw face rectangle
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (200, 200, 200), 1)

            # Focus on upper half of face (where eyes are)
            roi_gray  = gray[fy: fy + fh // 2, fx: fx + fw]
            roi_color = frame[fy: fy + fh // 2, fx: fx + fw]

            # --- Detect Eyes ---
            eyes = eye_cascade.detectMultiScale(
                roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
            )

            eye_closed_count = 0

            for (ex, ey, ew, eh) in eyes[:2]:   # Only look at first 2 eyes
                eyes_detected = True

                # Crop the eye region
                eye_crop = roi_color[ey: ey + eh, ex: ex + ew]

                # Predict: open or closed
                eye_input = preprocess_eye(eye_crop)
                prob_closed = model.predict(eye_input, verbose=0)[0][0]

                # Draw eye rectangle — red if closed, green if open
                if prob_closed > config.CLOSED_CONFIDENCE:
                    eye_color = (0, 0, 255)    # Red = closed
                    eye_closed_count += 1
                    label = f"Closed {prob_closed:.0%}"
                else:
                    eye_color = (0, 255, 0)    # Green = open
                    label = f"Open {1 - prob_closed:.0%}"

                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), eye_color, 2)
                cv2.putText(roi_color, label, (ex, ey - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, eye_color, 1)

            # Both eyes detected and both closed → increment drowsy counter
            if eyes_detected and eye_closed_count >= 1:
                closed_frames += 1
            else:
                closed_frames = max(0, closed_frames - 1)   # Slowly decrease

        # --- Alert Logic ---
        if closed_frames >= config.CLOSED_FRAME_THRESHOLD:
            is_alert = True
            play_alarm()
        else:
            is_alert = False

        # --- Draw UI ---
        frame = draw_status(frame, closed_frames, is_alert)

        cv2.imshow("DrowsyGuard — Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DrowsyGuard Real-time Detection")
    parser.add_argument(
        "--video", type=str, default=None,
        help="Path to video file (default: use webcam)"
    )
    args = parser.parse_args()

    source = args.video if args.video else 0
    main(video_source=source)
