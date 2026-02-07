from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
import gaze
from typing import Optional, List
from datetime import datetime
from collections import deque
import threading

app = FastAPI(title="Gaze Estimation API", version="1.0.0")

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions

model_path = "face_landmarker.task"
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path))

# Kalman Filter for smoothing
class KalmanFilter2D:
    def __init__(self, process_variance=0.05, measurement_variance=4.0):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.x = None
        self.y = None
        self.px = 0.1
        self.py = 0.1
        self.initialized = False
    
    def update(self, measurement_x, measurement_y):
        if not self.initialized:
            self.x = measurement_x
            self.y = measurement_y
            self.initialized = True
            return (self.x, self.y)
        
        kalman_gain_x = self.px / (self.px + self.measurement_variance)
        self.x = self.x + kalman_gain_x * (measurement_x - self.x)
        self.px = (1 - kalman_gain_x) * self.px + self.process_variance
        
        kalman_gain_y = self.py / (self.py + self.measurement_variance)
        self.y = self.y + kalman_gain_y * (measurement_y - self.y)
        self.py = (1 - kalman_gain_y) * self.py + self.process_variance
        
        return (self.x, self.y)

kalman_filter = KalmanFilter2D()

# Gaze history storage (timestamps and coordinates)
gaze_history = deque(maxlen=10000)  # Store up to 10000 gaze points
history_lock = threading.Lock()

# Response models
class GazePoint(BaseModel):
    x: float
    y: float
    confidence: Optional[float] = None

class GazeResponse(BaseModel):
    averaged_gaze: GazePoint
    left_eye_gaze: GazePoint
    right_eye_gaze: GazePoint
    smoothed_gaze: GazePoint

class GazeHistoryEntry(BaseModel):
    timestamp: str
    averaged_gaze: GazePoint
    left_eye_gaze: GazePoint
    right_eye_gaze: GazePoint
    smoothed_gaze: GazePoint

class GazeAtTimeResponse(BaseModel):
    timestamp: str
    averaged_gaze: GazePoint
    left_eye_gaze: GazePoint
    right_eye_gaze: GazePoint
    smoothed_gaze: GazePoint

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "Gaze Estimation API is running",
        "version": "1.0.0",
        "gaze_history_count": len(gaze_history)
    }

@app.post("/estimate-gaze", response_model=GazeResponse)
async def estimate_gaze(file: UploadFile = File(...)):
    """
    Estimate gaze position from an image.
    
    Args:
        file: Image file (jpg, png, etc)
    
    Returns:
        GazeResponse with gaze coordinates for both eyes and averaged gaze
    """
    try:
        # Read image file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect face landmarks
        with FaceLandmarker.create_from_options(options) as face_landmarker:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            results = face_landmarker.detect(mp_image)
        
        if not results.face_landmarks:
            raise HTTPException(status_code=400, detail="No face detected in image")
        
        # Estimate gaze
        gaze_result = gaze.gaze(image, results.face_landmarks[0])
        
        if gaze_result is None:
            raise HTTPException(status_code=400, detail="Could not estimate gaze")
        
        avg_gaze, left_gaze, right_gaze = gaze_result
        
        # Apply Kalman filter
        smoothed_gaze = kalman_filter.update(avg_gaze[0], avg_gaze[1])
        
        # Store in history with timestamp
        timestamp = datetime.now().isoformat()
        with history_lock:
            gaze_history.append({
                "timestamp": timestamp,
                "avg_gaze": avg_gaze,
                "left_gaze": left_gaze,
                "right_gaze": right_gaze,
                "smoothed_gaze": smoothed_gaze
            })
        
        return GazeResponse(
            averaged_gaze=GazePoint(x=avg_gaze[0], y=avg_gaze[1]),
            left_eye_gaze=GazePoint(x=left_gaze[0], y=left_gaze[1]),
            right_eye_gaze=GazePoint(x=right_gaze[0], y=right_gaze[1]),
            smoothed_gaze=GazePoint(x=smoothed_gaze[0], y=smoothed_gaze[1])
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-estimate-gaze")
async def batch_estimate_gaze(files: list[UploadFile] = File(...)):
    """
    Estimate gaze for multiple images at once.
    
    Args:
        files: List of image files
    
    Returns:
        List of GazeResponse objects
    """
    results = []
    
    for file in files:
        try:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                results.append({"filename": file.filename, "error": "Invalid image"})
                continue
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            with FaceLandmarker.create_from_options(options) as face_landmarker:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                face_results = face_landmarker.detect(mp_image)
            
            if not face_results.face_landmarks:
                results.append({"filename": file.filename, "error": "No face detected"})
                continue
            
            gaze_result = gaze.gaze(image, face_results.face_landmarks[0])
            
            if gaze_result is None:
                results.append({"filename": file.filename, "error": "Could not estimate gaze"})
                continue
            
            avg_gaze, left_gaze, right_gaze = gaze_result
            smoothed_gaze = kalman_filter.update(avg_gaze[0], avg_gaze[1])
            
            timestamp = datetime.now().isoformat()
            with history_lock:
                gaze_history.append({
                    "timestamp": timestamp,
                    "avg_gaze": avg_gaze,
                    "left_gaze": left_gaze,
                    "right_gaze": right_gaze,
                    "smoothed_gaze": smoothed_gaze
                })
            
            results.append({
                "filename": file.filename,
                "timestamp": timestamp,
                "averaged_gaze": {"x": avg_gaze[0], "y": avg_gaze[1]},
                "left_eye_gaze": {"x": left_gaze[0], "y": left_gaze[1]},
                "right_eye_gaze": {"x": right_gaze[0], "y": right_gaze[1]},
                "smoothed_gaze": {"x": smoothed_gaze[0], "y": smoothed_gaze[1]}
            })
        
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
    
    return {"results": results}

@app.get("/gaze-at-time")
async def gaze_at_time(timestamp: str = Query(..., description="ISO format timestamp (e.g., 2024-01-15T10:30:45.123456)")):
    """
    Get gaze coordinates at a specific timestamp.
    
    Args:
        timestamp: ISO format timestamp string
    
    Returns:
        GazeAtTimeResponse with coordinates closest to the requested time
    """
    if not gaze_history:
        raise HTTPException(status_code=404, detail="No gaze history available")
    
    try:
        requested_time = datetime.fromisoformat(timestamp)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid timestamp format. Use ISO format (e.g., 2024-01-15T10:30:45.123456)")
    
    with history_lock:
        # Find the entry closest to the requested timestamp
        closest_entry = min(gaze_history, 
                          key=lambda x: abs(datetime.fromisoformat(x["timestamp"]) - requested_time))
    
    return GazeAtTimeResponse(
        timestamp=closest_entry["timestamp"],
        averaged_gaze=GazePoint(x=closest_entry["avg_gaze"][0], y=closest_entry["avg_gaze"][1]),
        left_eye_gaze=GazePoint(x=closest_entry["left_gaze"][0], y=closest_entry["left_gaze"][1]),
        right_eye_gaze=GazePoint(x=closest_entry["right_gaze"][0], y=closest_entry["right_gaze"][1]),
        smoothed_gaze=GazePoint(x=closest_entry["smoothed_gaze"][0], y=closest_entry["smoothed_gaze"][1])
    )

@app.get("/gaze-history")
async def get_gaze_history(limit: int = Query(100, ge=1, le=10000), 
                          start_timestamp: Optional[str] = Query(None),
                          end_timestamp: Optional[str] = Query(None)):
    """
    Get gaze history within a time range.
    
    Args:
        limit: Maximum number of entries to return (default 100)
        start_timestamp: ISO format start timestamp (optional)
        end_timestamp: ISO format end timestamp (optional)
    
    Returns:
        List of GazeHistoryEntry objects
    """
    if not gaze_history:
        raise HTTPException(status_code=404, detail="No gaze history available")
    
    with history_lock:
        history_list = list(gaze_history)
    
    # Filter by timestamp range if provided
    if start_timestamp or end_timestamp:
        filtered_history = []
        for entry in history_list:
            entry_time = datetime.fromisoformat(entry["timestamp"])
            
            if start_timestamp:
                start_time = datetime.fromisoformat(start_timestamp)
                if entry_time < start_time:
                    continue
            
            if end_timestamp:
                end_time = datetime.fromisoformat(end_timestamp)
                if entry_time > end_time:
                    continue
            
            filtered_history.append(entry)
        
        history_list = filtered_history
    
    # Limit results
    history_list = history_list[-limit:]
    
    return {
        "count": len(history_list),
        "history": [
            {
                "timestamp": entry["timestamp"],
                "averaged_gaze": {"x": entry["avg_gaze"][0], "y": entry["avg_gaze"][1]},
                "left_eye_gaze": {"x": entry["left_gaze"][0], "y": entry["left_gaze"][1]},
                "right_eye_gaze": {"x": entry["right_gaze"][0], "y": entry["right_gaze"][1]},
                "smoothed_gaze": {"x": entry["smoothed_gaze"][0], "y": entry["smoothed_gaze"][1]}
            }
            for entry in history_list
        ]
    }

@app.delete("/clear-history")
async def clear_history():
    """Clear all gaze history"""
    with history_lock:
        gaze_history.clear()
    
    return {"status": "History cleared", "count": len(gaze_history)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
