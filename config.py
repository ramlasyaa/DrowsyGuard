# ============================================================
# DrowsyGuard — Configuration
# Tweak these settings to change detection behaviour
# ============================================================

# --- Eye State CNN ---
IMG_SIZE        = (64, 64)      # Resize each eye crop to this size
N_CLASSES       = 2             # 0 = Open, 1 = Closed
LEARNING_RATE   = 0.001
BATCH_SIZE      = 32
EPOCHS          = 20
VALIDATION_SPLIT = 0.2

# --- Dataset Paths ---
# Download the MRL Eye Dataset and point to your extracted folder
# Expected structure: data/open/ and data/closed/ with eye images
OPEN_EYE_DIR    = "data/open"
CLOSED_EYE_DIR  = "data/closed"
FEATURES_PATH   = "data/eye_features.npz"

# --- Haar Cascade Paths (comes with OpenCV — no download needed) ---
import cv2
CASCADE_DIR      = cv2.data.haarcascades
FACE_CASCADE     = CASCADE_DIR + "haarcascade_frontalface_default.xml"
EYE_CASCADE      = CASCADE_DIR + "haarcascade_eye_tree_eyeglasses.xml"

# --- Detection Thresholds ---
# How many consecutive "closed" frames before triggering alarm?
CLOSED_FRAME_THRESHOLD = 20     # ~2 seconds at 10fps

# Confidence needed to call an eye "closed"
CLOSED_CONFIDENCE = 0.65

# --- Save Paths ---
MODEL_PATH       = "drowsy_model.h5"
PLOT_PATH        = "results/training_curves.png"
CM_PATH          = "results/confusion_matrix.png"
ALARM_SOUND      = "alarm.wav"  # Optional: place a .wav alarm file here

# --- Labels ---
LABEL_OPEN   = 0
LABEL_CLOSED = 1
