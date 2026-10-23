from config import MODEL_PATH, SAMPLE_DATA_PATH
from generate_dataset import generate
from services.prediction_service import train_model

if __name__ == "__main__":
    if not SAMPLE_DATA_PATH.exists(): generate()
    print(train_model(SAMPLE_DATA_PATH, MODEL_PATH))
