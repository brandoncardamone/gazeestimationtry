# Gaze Estimation API

A FastAPI-based REST API for eye gaze estimation using MediaPipe and custom gaze tracking algorithms.

## Features

- **Single image gaze estimation** - Analyze a single image for gaze coordinates
- **Batch gaze estimation** - Process multiple images at once
- **Gaze history tracking** - Automatically stores all gaze estimations with timestamps
- **Time-based queries** - Retrieve gaze coordinates at specific timestamps
- **Gaze history range queries** - Get gaze data within a time range
- **Kalman filtering** - Smooths gaze coordinates for stable tracking
- **Dual-eye tracking** - Estimates gaze from both eyes with averaged output

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure `face_landmarker.task` model file is in the same directory as the API

## Running the API

Start the server:
```bash
python api.py
```

Or using uvicorn:
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

## API Documentation

Once the server is running, access the interactive API documentation:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Endpoints

### Health Check
```
GET /
```
Returns API status and gaze history count.

### Estimate Gaze from Single Image
```
POST /estimate-gaze
Content-Type: multipart/form-data

Body:
- file: <image_file>
```

Returns gaze coordinates for averaged, left eye, right eye, and smoothed gaze.

**Response:**
```json
{
  "averaged_gaze": {"x": 640.5, "y": 360.2},
  "left_eye_gaze": {"x": 638.1, "y": 361.0},
  "right_eye_gaze": {"x": 642.9, "y": 359.4},
  "smoothed_gaze": {"x": 640.3, "y": 360.1}
}
```

### Batch Estimate Gaze
```
POST /batch-estimate-gaze
Content-Type: multipart/form-data

Body:
- files: <image_file_1>, <image_file_2>, ...
```

Returns gaze estimations for all provided images with timestamps.

### Get Gaze at Specific Time
```
GET /gaze-at-time?timestamp=2024-01-15T10:30:45.123456
```

Returns the gaze coordinates closest to the specified timestamp.

**Parameters:**
- `timestamp` (required): ISO format timestamp (e.g., `2024-01-15T10:30:45.123456`)

**Response:**
```json
{
  "timestamp": "2024-01-15T10:30:45.123456",
  "averaged_gaze": {"x": 640.5, "y": 360.2},
  "left_eye_gaze": {"x": 638.1, "y": 361.0},
  "right_eye_gaze": {"x": 642.9, "y": 359.4},
  "smoothed_gaze": {"x": 640.3, "y": 360.1}
}
```

### Get Gaze History
```
GET /gaze-history?limit=100&start_timestamp=2024-01-15T10:30:00&end_timestamp=2024-01-15T10:31:00
```

Returns gaze history within optional time range.

**Parameters:**
- `limit` (optional): Maximum entries to return, default 100, max 10000
- `start_timestamp` (optional): ISO format start time
- `end_timestamp` (optional): ISO format end time

**Response:**
```json
{
  "count": 50,
  "history": [
    {
      "timestamp": "2024-01-15T10:30:15.123456",
      "averaged_gaze": {"x": 640.5, "y": 360.2},
      "left_eye_gaze": {"x": 638.1, "y": 361.0},
      "right_eye_gaze": {"x": 642.9, "y": 359.4},
      "smoothed_gaze": {"x": 640.3, "y": 360.1}
    },
    ...
  ]
}
```

### Clear History
```
DELETE /clear-history
```

Clears all stored gaze history.

## Usage Examples

### Using curl

**Single image estimation:**
```bash
curl -X POST "http://localhost:8000/estimate-gaze" \
  -F "file=@image.jpg"
```

**Get gaze at specific time:**
```bash
curl "http://localhost:8000/gaze-at-time?timestamp=2024-01-15T10:30:45.123456"
```

**Get recent gaze history:**
```bash
curl "http://localhost:8000/gaze-history?limit=50"
```

### Using Python requests

```python
import requests

# Single image
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/estimate-gaze',
        files={'file': f}
    )
    print(response.json())

# Get gaze at time
response = requests.get(
    'http://localhost:8000/gaze-at-time',
    params={'timestamp': '2024-01-15T10:30:45.123456'}
)
print(response.json())

# Get history
response = requests.get(
    'http://localhost:8000/gaze-history',
    params={'limit': 100}
)
print(response.json())
```

## Features

- **Dual-eye gaze estimation**: Tracks both eyes independently and provides averaged gaze
- **Kalman filtering**: Smooths gaze coordinates to reduce jitter
- **Timestamp tracking**: Automatically records when each gaze estimation occurs
- **Time-based retrieval**: Query gaze data by specific timestamp or time range
- **Thread-safe operations**: Handles concurrent requests safely
- **Batch processing**: Efficiently process multiple images

## Architecture

- **FastAPI**: Modern async web framework
- **MediaPipe**: Face detection and landmark tracking
- **Pydantic**: Data validation
- **OpenCV**: Image processing
- **Kalman Filter**: Gaze smoothing algorithm

## Performance Notes

- History is stored in-memory with a maximum capacity of 10,000 entries
- Each entry consumes minimal memory (~200 bytes)
- API can handle concurrent requests safely with thread locking
- Gaze estimation time depends on image size and system performance

## License

MIT
