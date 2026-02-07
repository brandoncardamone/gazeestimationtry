import mediapipe as mp
import cv2
import gaze
import matplotlib.pyplot as plt
import pyautogui
import numpy as np
from mediapipe.tasks.python import vision

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions

# Simple Kalman Filter for 2D gaze smoothing
class KalmanFilter2D:
    def __init__(self, process_variance=0.05, measurement_variance=4.0):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.x = None
        self.y = None
        self.px = 0.1  # Position variance for x
        self.py = 0.1  # Position variance for y
        self.initialized = False
    
    def update(self, measurement_x, measurement_y):
        if not self.initialized:
            self.x = measurement_x
            self.y = measurement_y
            self.initialized = True
            return (self.x, self.y)
        
        # Kalman filter update for X
        kalman_gain_x = self.px / (self.px + self.measurement_variance)
        self.x = self.x + kalman_gain_x * (measurement_x - self.x)
        self.px = (1 - kalman_gain_x) * self.px + self.process_variance
        
        # Kalman filter update for Y
        kalman_gain_y = self.py / (self.py + self.measurement_variance)
        self.y = self.y + kalman_gain_y * (measurement_y - self.y)
        self.py = (1 - kalman_gain_y) * self.py + self.process_variance
        
        return (self.x, self.y)

# Path to the face landmarker model
model_path = "face_landmarker.task"

# Create a face landmarker instance:
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path))

# List to store all gaze coordinates
gaze_points = []
left_gaze_points = []
right_gaze_points = []

# Disable pyautogui fail-safe (you can move mouse to corner to stop, or use Ctrl+C)
pyautogui.FAILSAFE = False  # Disabled during calibration to avoid triggering fail-safe at corner points

# Get screen dimensions
screen_width, screen_height = pyautogui.size()

# camera stream:
cap = cv2.VideoCapture(0)  # camera index 0

# Get camera frame dimensions
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Calibration variables
calibration_points = {
    'top_left': None,
    'top_right': None,
    'bottom_left': None,
    'bottom_right': None,
    'center': None
}
calibration_gaze = {
    'top_left': [],
    'top_right': [],
    'bottom_left': [],
    'bottom_right': [],
    'center': []
}
calibration_mode = True
current_calibration_point = 'center'
calibration_counter = 0

# Initialize Kalman filter for gaze smoothing
kalman_filter = KalmanFilter2D(process_variance=0.05, measurement_variance=4.0)

def perform_calibration(face_landmarker, cap, image):
    global calibration_mode, current_calibration_point, calibration_counter
    global calibration_gaze, calibration_points
    
    calibration_sequence = ['center', 'top_left', 'top_right', 'bottom_left', 'bottom_right']
    calibration_screen_pos = {
        'center': (screen_width // 2, screen_height // 2),
        'top_left': (100, 100),
        'top_right': (screen_width - 100, 100),
        'bottom_left': (100, screen_height - 100),
        'bottom_right': (screen_width - 100, screen_height - 100)
    }
    
    # Draw crosshair on camera feed showing which point to look at
    pos = calibration_screen_pos[current_calibration_point]
    # Scale position from screen to camera feed coordinates
    cam_x = int((pos[0] / screen_width) * image.shape[1])
    cam_y = int((pos[1] / screen_height) * image.shape[0])
    
    cv2.circle(image, (cam_x, cam_y), 30, (0, 255, 255), 3)
    cv2.circle(image, (cam_x, cam_y), 5, (0, 255, 255), -1)
    cv2.putText(image, f'Look at the dot: {current_calibration_point}', (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    cv2.putText(image, f'Collecting {calibration_counter + 1}/30', (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    
    success, cal_image = cap.read()
    if success:
        cal_image.flags.writeable = False
        cal_image = cv2.cvtColor(cal_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cal_image)
        results = face_landmarker.detect(mp_image)
        
        if results.face_landmarks:
            gaze_result = gaze.gaze(cal_image, results.face_landmarks[0])
            if gaze_result is not None:
                avg_gaze, _, _ = gaze_result
                calibration_gaze[current_calibration_point].append(avg_gaze)
                calibration_counter += 1
                
                if calibration_counter >= 30:  # Collect 30 frames per point
                    # Average the gaze coordinates for this calibration point
                    avg_x = np.mean([g[0] for g in calibration_gaze[current_calibration_point]])
                    avg_y = np.mean([g[1] for g in calibration_gaze[current_calibration_point]])
                    calibration_points[current_calibration_point] = (avg_x, avg_y)
                    print(f"Calibrated {current_calibration_point}: gaze=({avg_x:.1f}, {avg_y:.1f})")
                    
                    # Move to next calibration point
                    idx = calibration_sequence.index(current_calibration_point)
                    if idx < len(calibration_sequence) - 1:
                        current_calibration_point = calibration_sequence[idx + 1]
                        calibration_counter = 0
                    else:
                        calibration_mode = False
                        print("Calibration complete!")
    
    return image

def gaze_to_screen(gaze_point):
    """Convert gaze coordinates to screen coordinates using calibration"""
    if not all(calibration_points.values()):
        return None
    
    # Get calibration bounds - find min and max gaze values
    cal_points_list = list(calibration_points.values())
    cal_xs = [p[0] for p in cal_points_list]
    cal_ys = [p[1] for p in cal_points_list]
    
    min_cal_x = min(cal_xs)
    max_cal_x = max(cal_xs)
    min_cal_y = min(cal_ys)
    max_cal_y = max(cal_ys)
    
    gaze_x, gaze_y = gaze_point
    
    # Clamp gaze values to calibration range
    gaze_x = max(min_cal_x, min(gaze_x, max_cal_x))
    gaze_y = max(min_cal_y, min(gaze_y, max_cal_y))
    
    # Linear interpolation: map gaze range to screen range
    # REVERSE X direction: invert the interpolation so looking left moves cursor right
    screen_x = int(np.interp(gaze_x, [min_cal_x, max_cal_x], [screen_width, 0]))
    screen_y = int(np.interp(gaze_y, [min_cal_y, max_cal_y], [0, screen_height]))
    
    # Clamp values to screen boundaries
    screen_x = max(0, min(screen_x, screen_width - 1))
    screen_y = max(0, min(screen_y, screen_height - 1))
    
    return (screen_x, screen_y)

with FaceLandmarker.create_from_options(options) as face_landmarker:
    # Create fullscreen window
    cv2.namedWindow('output window', cv2.WINDOW_NORMAL)
    cv2.setWindowProperty('output window', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    while cap.isOpened():
        success, image = cap.read()
        if not success:  # no frame input
            print("Ignoring empty camera frame.")
            continue
        
        image.flags.writeable = False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # frame to RGB for the face-mesh model
        
        if calibration_mode:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image = perform_calibration(face_landmarker, cap, image)
            cv2.imshow('output window', image)
            if cv2.waitKey(2) & 0xFF == 27:
                break
            continue
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        
        # Detect face landmarks
        results = face_landmarker.detect(mp_image)
        
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # frame back to BGR for OpenCV

        if results.face_landmarks:
            gaze_result = gaze.gaze(image, results.face_landmarks[0])  # gaze estimation
            if gaze_result is not None:
                avg_gaze, left_gaze, right_gaze = gaze_result
                gaze_points.append(avg_gaze)
                left_gaze_points.append(left_gaze)
                right_gaze_points.append(right_gaze)
                
                # Apply Kalman filter to smooth gaze coordinates
                smoothed_gaze = kalman_filter.update(avg_gaze[0], avg_gaze[1])
                
                # Convert smoothed gaze to screen coordinates using calibration
                screen_pos = gaze_to_screen(smoothed_gaze)
                if screen_pos is not None:
                    # Move mouse cursor to calibrated and smoothed gaze position
                    pyautogui.moveTo(screen_pos[0], screen_pos[1], duration=0)
                    
                    # Draw a large red semi-transparent circle around the cursor position
                    # Convert screen coordinates back to camera frame coordinates
                    cam_x = int((screen_pos[0] / screen_width) * frame_width)
                    cam_y = int((screen_pos[1] / screen_height) * frame_height)
                    
                    # Create overlay for transparency
                    overlay = image.copy()
                    cv2.circle(overlay, (cam_x, cam_y), 40, (0, 0, 255), -1)  # Red circle
                    # Blend overlay with original image for transparency
                    cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
                    # Draw circle outline in solid red
                    cv2.circle(image, (cam_x, cam_y), 40, (0, 0, 255), 3)

        cv2.imshow('output window', image)
        if cv2.waitKey(2) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()

# Plot all gaze points
if gaze_points:
    # Average gaze points
    x_coords = [point[0] for point in gaze_points]
    y_coords = [point[1] for point in gaze_points]
    
    # Left eye gaze points
    left_x_coords = [point[0] for point in left_gaze_points]
    left_y_coords = [point[1] for point in left_gaze_points]
    
    # Right eye gaze points
    right_x_coords = [point[0] for point in right_gaze_points]
    right_y_coords = [point[1] for point in right_gaze_points]
    
    plt.figure(figsize=(12, 8))
    plt.scatter(left_x_coords, left_y_coords, alpha=0.5, s=20, color='blue', label='Left Eye')
    plt.scatter(right_x_coords, right_y_coords, alpha=0.5, s=20, color='red', label='Right Eye')
    plt.scatter(x_coords, y_coords, alpha=0.3, s=10, color='green', label='Averaged Gaze')
    plt.xlabel('X Coordinate (pixels)')
    plt.ylabel('Y Coordinate (pixels)')
    plt.title('Gaze Tracking - All Gaze Locations (Both Eyes)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
else:
    print("No gaze points recorded.")
