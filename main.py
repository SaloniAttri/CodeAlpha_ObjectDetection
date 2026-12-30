# Run in Google Colab after: pip install ultralytics
from google.colab import files
from ultralytics import YOLO

uploaded = files.upload()
video_path = list(uploaded.keys())[0]

model = YOLO("yolo11n.pt")
results = model.track(source=video_path, tracker="bytetrack.yaml",
                      save=True, stream=True)

for r in results:
    pass

print(model.predictor.save_dir)
