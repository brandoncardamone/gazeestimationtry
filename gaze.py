import cv2
import numpy as np
from helpers import relative, relativeT


def gaze(frame, landmarks):
    """
    The gaze function gets an image and face landmarks from mediapipe framework.
    The function draws the gaze direction into the frame.
    
    Args:
        frame: OpenCV image frame
        landmarks: List of NormalizedLandmark objects from MediaPipe FaceLandmarker
    """

    '''
    2D image points.
    relative takes mediapipe points that is normalized to [-1, 1] and returns image points
    at (x,y) format
    '''
    image_points = np.array([
        relative(landmarks[4], frame.shape),  # Nose tip
        relative(landmarks[152], frame.shape),  # Chin
        relative(landmarks[263], frame.shape),  # Left eye left corner
        relative(landmarks[33], frame.shape),  # Right eye right corner
        relative(landmarks[287], frame.shape),  # Left Mouth corner
        relative(landmarks[57], frame.shape)  # Right mouth corner
    ], dtype="double")

    '''
    2D image points.
    relativeT takes mediapipe points that is normalized to [-1, 1] and returns image points
    at (x,y,0) format
    '''
    image_points1 = np.array([
        relativeT(landmarks[4], frame.shape),  # Nose tip
        relativeT(landmarks[152], frame.shape),  # Chin
        relativeT(landmarks[263], frame.shape),  # Left eye, left corner
        relativeT(landmarks[33], frame.shape),  # Right eye, right corner
        relativeT(landmarks[287], frame.shape),  # Left Mouth corner
        relativeT(landmarks[57], frame.shape)  # Right mouth corner
    ], dtype="double")

    # 3D model points.
    model_points = np.array([
        (0.0, 0.0, 0.0),  # Nose tip
        (0, -63.6, -12.5),  # Chin
        (-43.3, 32.7, -26),  # Left eye, left corner
        (43.3, 32.7, -26),  # Right eye, right corner
        (-28.9, -28.9, -24.1),  # Left Mouth corner
        (28.9, -28.9, -24.1)  # Right mouth corner
    ])

    '''
    3D model eye points
    The center of the eye ball
    '''
    Eye_ball_center_right = np.array([[-29.05], [32.7], [-39.5]])
    Eye_ball_center_left = np.array([[29.05], [32.7], [-39.5]])  # the center of the left eyeball as a vector.

    '''
    camera matrix estimation
    '''
    focal_length = frame.shape[1]
    center = (frame.shape[1] / 2, frame.shape[0] / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )

    dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion
    (success, rotation_vector, translation_vector) = cv2.solvePnP(model_points, image_points, camera_matrix,
                                                                  dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

    # 2d pupil location
    left_pupil = relative(landmarks[468], frame.shape)
    right_pupil = relative(landmarks[473], frame.shape)

    # Transformation between image point to world point
    _, transformation, _ = cv2.estimateAffine3D(image_points1, model_points)  # image to world transformation

    if transformation is not None:  # if estimateAffine3D secsseded
        # Calculate gaze for LEFT eye
        left_pupil_world_cord = transformation @ np.array([[left_pupil[0], left_pupil[1], 0, 1]]).T
        left_S = Eye_ball_center_left + (left_pupil_world_cord - Eye_ball_center_left) * 10
        (left_eye_pupil2D, _) = cv2.projectPoints((int(left_S[0, 0]), int(left_S[1, 0]), int(left_S[2, 0])), rotation_vector,
                                             translation_vector, camera_matrix, dist_coeffs)
        (left_head_pose, _) = cv2.projectPoints((int(left_pupil_world_cord[0, 0]), int(left_pupil_world_cord[1, 0]), int(40)),
                                           rotation_vector,
                                           translation_vector, camera_matrix, dist_coeffs)
        left_gaze = left_pupil + (left_eye_pupil2D[0][0] - left_pupil) - (left_head_pose[0][0] - left_pupil)

        # Calculate gaze for RIGHT eye
        right_pupil_world_cord = transformation @ np.array([[right_pupil[0], right_pupil[1], 0, 1]]).T
        right_S = Eye_ball_center_right + (right_pupil_world_cord - Eye_ball_center_right) * 10
        (right_eye_pupil2D, _) = cv2.projectPoints((int(right_S[0, 0]), int(right_S[1, 0]), int(right_S[2, 0])), rotation_vector,
                                             translation_vector, camera_matrix, dist_coeffs)
        (right_head_pose, _) = cv2.projectPoints((int(right_pupil_world_cord[0, 0]), int(right_pupil_world_cord[1, 0]), int(40)),
                                           rotation_vector,
                                           translation_vector, camera_matrix, dist_coeffs)
        right_gaze = right_pupil + (right_eye_pupil2D[0][0] - right_pupil) - (right_head_pose[0][0] - right_pupil)

        # Average the two eye gaze vectors
        gaze = (left_gaze + right_gaze) / 2

        # Draw gaze lines from both eyes
        left_p1 = (int(left_pupil[0]), int(left_pupil[1]))
        left_p2 = (int(left_gaze[0]), int(left_gaze[1]))
        cv2.line(frame, left_p1, left_p2, (255, 0, 0), 2)  # Blue for left eye
        
        right_p1 = (int(right_pupil[0]), int(right_pupil[1]))
        right_p2 = (int(right_gaze[0]), int(right_gaze[1]))
        cv2.line(frame, right_p1, right_p2, (0, 0, 255), 2)  # Red for right eye
        
        # Display gaze coordinates on the frame
        gaze_x = int(gaze[0])
        gaze_y = int(gaze[1])
        cv2.circle(frame, (gaze_x, gaze_y), 5, (0, 255, 0), -1)  # Draw circle at average gaze point
        cv2.putText(frame, f'Gaze: ({gaze_x}, {gaze_y})', (gaze_x + 10, gaze_y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Return averaged gaze coordinates and individual eye gaze coordinates
        left_gaze_x = int(left_gaze[0])
        left_gaze_y = int(left_gaze[1])
        right_gaze_x = int(right_gaze[0])
        right_gaze_y = int(right_gaze[1])
        return (gaze_x, gaze_y), (left_gaze_x, left_gaze_y), (right_gaze_x, right_gaze_y)
    
    return None
