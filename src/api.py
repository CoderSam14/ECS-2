from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
from PIL import Image
import time

from model import get_model
from dataset import load_mean_std, get_transforms


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


MODEL_CONFIG = {
    "my_presence": {
        "checkpoint": r"C:\#Self Study\ECS-2\src\checkpoints\MY_P_best.pth",
        "dataset": r"C:\#Self Study\ECS-2\DataSet\MY_P",
        "num_classes": 4,
        "labels": [
            "No presence",
            "Presence at 2.7m",
            "Presence at 3.9m",
            "Presence at 5.1m"
        ]
    },
    "my_activity": {
        "checkpoint": r"C:\#Self Study\ECS-2\src\checkpoints\MY_A_best.pth",
        "dataset": r"C:\#Self Study\ECS-2\DataSet\MY_A",
        "num_classes": 3,
        "labels": [
            "Standing",
            "Squats",
            "Walking"
        ]
    }
}


models = {}
transforms_map = {}
latest_results = {}


print("\n🚀 Loading models...\n")

for name, cfg in MODEL_CONFIG.items():
    print(f"Loading {name}...")

    mean, std = load_mean_std(cfg["dataset"])

    model = get_model(
        num_classes=cfg["num_classes"],
        pretrained=False,
        in_channels=1
    )

    model.load_state_dict(torch.load(cfg["checkpoint"], map_location=device))
    model.to(device)
    model.eval()

    models[name] = model
    transforms_map[name] = get_transforms(mean, std, is_train=False)
    latest_results[name] = None

print("\n✅ Models loaded\n")


def run_inference(model_name, image):
    model = models[model_name]
    transform = transforms_map[model_name]
    labels = MODEL_CONFIG[model_name]["labels"]

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)

    result = {
        "class_id": int(pred.item()),
        "label": labels[pred.item()],
        "confidence": float(confidence.item()),
        "timestamp": time.time()
    }

    latest_results[model_name] = result
    return result


@app.get("/")
def home():
    return {"message": "🔥 CSI API (My Models Only)"}


@app.post("/predict/presence")
async def predict_presence(file: UploadFile = File(...)):
    image = Image.open(file.file).convert('L')
    return run_inference("my_presence", image)


@app.post("/predict/activity")
async def predict_activity(file: UploadFile = File(...)):
    image = Image.open(file.file).convert('L')
    return run_inference("my_activity", image)


@app.get("/latest/presence")
def latest_presence():
    return latest_results["my_presence"] or {"message": "No predictions yet"}


@app.get("/latest/activity")
def latest_activity():
    return latest_results["my_activity"] or {"message": "No predictions yet"}