# Traffic Sign Recognition — MLOps Pipeline

A containerized REST API for traffic sign detection using a trained YOLO model and FastAPI.

## Project Overview

This project deploys a trained traffic-sign detection model as a REST API.

The application:

1. Receives an image through an HTTP request.
2. Loads the trained YOLO model.
3. Runs object detection on the uploaded image.
4. Returns the detected traffic signs as JSON.
5. Can be packaged and executed inside a Docker container.

## Technologies Used

- Python 3.12
- FastAPI
- Uvicorn
- Ultralytics YOLO
- PyTorch
- OpenCV
- Docker
- Docker Desktop

## Project Structure

```text
Task_10_MLOps_Pipeline/
│
├── app/
│   └── main.py
│
├── models/
│   └── traffic_sign_best.pt
│
├── tests/
│
├── check_model.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Model

The deployed model is:

```text
models/traffic_sign_best.pt
```

The model was successfully loaded and verified locally.

Model information:

- Model type: YOLO
- Number of classes: 43
- Class names: `class_0` through `class_42`

The model path is resolved inside the container as:

```text
/app/models/traffic_sign_best.pt
```

## Requirements

The main Python dependencies are listed in `requirements.txt`:

```text
fastapi
uvicorn
python-multipart
ultralytics
```

Ultralytics installs the additional dependencies required for model inference, including PyTorch and OpenCV.

## Running Locally

Activate the Python virtual environment and make sure the dependencies are installed.

From the project directory:

```powershell
cd "E:\Internship-Tasks\Task_10_MLOps_Pipeline"
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the API:

```powershell
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Documentation

FastAPI automatically provides interactive Swagger documentation.

Open:

```text
http://127.0.0.1:8000/docs
```

The main prediction endpoint is:

```text
POST /predict
```

It accepts an image as a multipart form upload.

## API Endpoint

### `POST /predict`

Upload an image to receive traffic-sign detections.

### Request

The request uses:

```text
Content-Type: multipart/form-data
```

with the field:

```text
file
```

### Example using cURL

On Windows PowerShell:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@E:\path\to\image.jpg"
```

The image path must point to an actual image file available on the host machine.

For example, during testing an image from the previous Traffic Sign Recognition task was used:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@E:\Internship-Tasks\Task_8_Traffic_Sign_Recognition\notebooks\runs\detect\predict-2\00002.jpg"
```

## Example Response

A successful request returns HTTP `200` with JSON similar to:

```json
{
  "status": "success",
  "filename": "00002.jpg",
  "num_detections": 1,
  "detections": [
    {
      "class_id": 10,
      "class_name": "class_10",
      "confidence": 0.6651,
      "bbox": [
        1266.2,
        554.93,
        1299.88,
        589.41
      ]
    }
  ]
}
```

### Response Fields

| Field | Description |
|---|---|
| `status` | Indicates whether the request was successful |
| `filename` | Name of the uploaded image |
| `num_detections` | Number of detected objects |
| `class_id` | Numeric class identifier |
| `class_name` | Predicted class name |
| `confidence` | Model confidence score |
| `bbox` | Bounding box coordinates |

## Docker

The application is containerized using Docker.

### Dockerfile

The Docker image is based on:

```text
python:3.12-slim
```

The container:

1. Creates `/app` as the working directory.
2. Copies `requirements.txt`.
3. Installs the Python dependencies.
4. Copies the `app` directory.
5. Copies the trained model.
6. Exposes port `8000`.
7. Starts the FastAPI application with Uvicorn.

### Build the Docker Image

Make sure Docker Desktop is running, then execute:

```powershell
cd "E:\Internship-Tasks\Task_10_MLOps_Pipeline"
```

Build the image:

```powershell
docker build -t traffic-sign-api .
```

Verify the image:

```powershell
docker images
```

Expected image name:

```text
traffic-sign-api
```

### Run the Container

```powershell
docker run -d -p 8000:8000 --name traffic-sign-container traffic-sign-api
```

Check running containers:

```powershell
docker ps
```

The container should expose:

```text
0.0.0.0:8000 -> 8000
```

### Check Container Logs

```powershell
docker logs traffic-sign-container
```

A successful startup contains messages similar to:

```text
Started server process
Application startup complete.
Uvicorn running on http://0.0.0.0:8000
```

## Docker API Testing

When the container is running, the API can be accessed from the host machine using:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Test the prediction endpoint:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@E:\path\to\image.jpg"
```

## Model Verification

The project includes `check_model.py` for verifying that the model exists and can be loaded.

Run:

```powershell
python .\check_model.py
```

Successful verification confirms:

```text
Model exists: True
Model loaded successfully!
Number of classes: 43
```

## Validation and Testing

The deployed API was tested successfully through the FastAPI Swagger UI and cURL.

The `/predict` endpoint returned:

```text
HTTP 200 OK
```

A test image produced one detected object with:

```text
class_id: 10
class_name: class_10
confidence: 0.6651
```

The Docker container was also verified as running with port `8000` mapped to the host.

## Troubleshooting

### Docker daemon is not running

If Docker reports an error such as:

```text
failed to connect to the docker API
```

make sure Docker Desktop is running.

Check its status:

```powershell
docker desktop status
```

Then verify the Docker server:

```powershell
docker info
```

A working setup should show both `Client` and `Server` information.

### Container exits immediately

Check the container status:

```powershell
docker ps -a
```

Then inspect the logs:

```powershell
docker logs traffic-sign-container
```

### Container name already exists

If Docker reports:

```text
The container name "/traffic-sign-container" is already in use
```

remove the old container:

```powershell
docker rm traffic-sign-container
```

Then run the container again.

### Image file cannot be found by cURL

If cURL returns:

```text
Failed to open/read local data from file/application
```

the image path supplied after `file=@` is incorrect or the file does not exist at that location.

Find available images with:

```powershell
Get-ChildItem -Recurse -Include *.jpg,*.jpeg,*.png,*.ppm -File
```

Then use the full path to an existing image.

## Important Notes

- The trained model is included in the Docker image through the `models` directory.
- Input test images do not need to be copied into the Docker image; they can be uploaded to the API from the host machine.
- The API only needs the model and application files inside the container to perform inference.
- Docker Desktop must be running before building or running containers.
- The API is exposed on port `8000`.

## Final Status

The MLOps deployment is operational:

- [x] Trained YOLO model available
- [x] Model loading verified
- [x] FastAPI application implemented
- [x] `/predict` endpoint working
- [x] Swagger documentation available
- [x] Docker image built successfully
- [x] Docker container running successfully
- [x] Prediction tested successfully through the container
- [x] HTTP `200 OK` response verified

## Conclusion

This project demonstrates the deployment of a trained traffic-sign detection model as a containerized FastAPI service.

The final system provides a simple REST interface for image-based traffic-sign detection and can be run consistently using Docker.
