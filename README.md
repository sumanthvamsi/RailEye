# RailEye: AI Crowd Management and Safety for Railway Stations

RailEye uses existing CCTV feeds to help railway staff manage crowds and spot safety incidents in real time. It is a team project, and the work was published at **IEEE ICCCNT 2024**:
"Using Existing CCTV Networks for Crowd Management and Crime Prevention using Deep Learning" ([DOI: 10.1109/ICCCNT61001.2024.10724898](https://doi.org/10.1109/ICCCNT61001.2024.10724898)).

## Modules

1. **Crowd management:** counts people in each frame with YOLOv5 and raises an alert when people enter a marked restricted area (for example, near the platform edge). Frames with violations are saved for review.
2. **Anomaly detection and crime classification:** classifies short video clips into incident categories with a 3D CNN (ResNet-50 based) trained on 16-frame sequences.
3. **Person tracking and re-identification:** tracks people across frames with DeepSORT (Kalman filter + appearance matching) and supports re-identifying a person across cameras.
4. **Pose estimation:** detects human keypoints to support activity analysis.

Results are shown on a Django dashboard with video upload, tracking views and a suspects view.

## Tech stack

Python · PyTorch · OpenCV · YOLOv5 · DeepSORT · Django · HTML/CSS/JavaScript · Docker

## Project structure

```
home/
  crowd_manage.py          # YOLOv5 crowd count and restricted-area alerts
  PeopleCounter.py         # people counting
  dl_scripts/
    Crime/                 # 3D CNN incident classification
    Tracking/deep_sort/    # DeepSORT multi-object tracking
    person_reid/           # person re-identification
    Pose/                  # pose estimation
    anomaly_detector/      # anomaly detection
api/                       # REST API
core/                      # Django settings
```

## Run locally

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Model weights and sample videos are needed for the deep learning modules.

## Author

Sumanth Vamsi Mannapalla. Master of Data Science (RMIT University).
