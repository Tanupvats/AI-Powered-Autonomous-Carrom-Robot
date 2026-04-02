import os
import json
import cv2
import yaml
import shutil
import random
from glob import glob
from ultralytics import YOLO

# --- Configuration ---
# Inputs from your previous augmentation step
AUG_IMG_DIR = "aug_board"
AUG_JSON_DIR = "aug_json_files"

# YOLO Dataset Output Paths
YOLO_DATASET_DIR = "datasets/carrom_board"
TRAIN_SPLIT = 0.8  # 80% training, 20% validation

# Classes found in your JSON
CLASSES = ["white_coin", "black_coin", "queen", "stricker", "pocket"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

def create_yolo_dataset_structure():
    """Creates the exact folder hierarchy required by YOLOv8."""
    dirs = [
        f"{YOLO_DATASET_DIR}/images/train",
        f"{YOLO_DATASET_DIR}/images/val",
        f"{YOLO_DATASET_DIR}/labels/train",
        f"{YOLO_DATASET_DIR}/labels/val"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        
def convert_to_yolo_format():
    """Converts custom JSONs to YOLO format and splits into Train/Val sets."""
    print("Converting custom JSON annotations to YOLO format...")
    create_yolo_dataset_structure()
    
    img_files = glob(os.path.join(AUG_IMG_DIR, "*.jpg")) + glob(os.path.join(AUG_IMG_DIR, "*.png"))
    random.shuffle(img_files)
    
    split_idx = int(len(img_files) * TRAIN_SPLIT)
    train_files = img_files[:split_idx]
    val_files = img_files[split_idx:]
    
    def process_split(files, split_name):
        for img_path in files:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            json_path = os.path.join(AUG_JSON_DIR, f"{base_name}.json")
            
            if not os.path.exists(json_path):
                continue
                
            # Read image to get width and height for normalization
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]
            
            with open(json_path, 'r') as f:
                data = json.load(f)
                
            yolo_labels = []
            for item in data:
                label_name = item.get("labels", {}).get("labelName")
                rect = item.get("rectMask")
                
                if label_name not in CLASS_TO_ID or not rect:
                    continue
                    
                class_id = CLASS_TO_ID[label_name]
                
                # YOLO format requires: class_id center_x center_y width height (normalized 0 to 1)
                x_min, y_min = rect["xMin"], rect["yMin"]
                w, h = rect["width"], rect["height"]
                
                center_x = (x_min + w / 2.0) / img_w
                center_y = (y_min + h / 2.0) / img_h
                norm_w = w / img_w
                norm_h = h / img_h
                
                # Clamp values between 0 and 1 just to be safe
                center_x = max(0.0, min(1.0, center_x))
                center_y = max(0.0, min(1.0, center_y))
                norm_w = max(0.0, min(1.0, norm_w))
                norm_h = max(0.0, min(1.0, norm_h))
                
                yolo_labels.append(f"{class_id} {center_x:.6f} {center_y:.6f} {norm_w:.6f} {norm_h:.6f}")
                
            # Copy image to YOLO directory
            shutil.copy(img_path, f"{YOLO_DATASET_DIR}/images/{split_name}/{os.path.basename(img_path)}")
            
            # Save YOLO label txt file
            txt_path = f"{YOLO_DATASET_DIR}/labels/{split_name}/{base_name}.txt"
            with open(txt_path, 'w') as f:
                f.write("\n".join(yolo_labels))
                
    process_split(train_files, "train")
    process_split(val_files, "val")
    
    # Generate data.yaml for YOLO training
    yaml_content = {
        "path": os.path.abspath(YOLO_DATASET_DIR),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(CLASSES)}
    }
    
    yaml_path = f"{YOLO_DATASET_DIR}/data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, sort_keys=False)
        
    print(f"Dataset ready! Saved to {YOLO_DATASET_DIR}")
    return yaml_path

def train_model(yaml_path):
    """Trains the YOLOv8 model while mitigating class imbalance."""
    print("\n--- Starting YOLOv8 Training ---")
    
    # Load a pretrained YOLOv8 Nano model
    model = YOLO("yolov8n.pt")
    
    # Train the model with class imbalance parameters
    results = model.train(
        data=yaml_path,
        epochs=50,
        imgsz=640,
        batch=16,
        name="carrom_detector",
        
        # --- Class Imbalance Mitigations ---
        # 1. Copy-Paste Augmentation: Copies minority objects and pastes them onto random backgrounds
        copy_paste=0.3,
        
        # 2. Mixup & Mosaic (standard but helpful for generalization)
        mixup=0.1,
        mosaic=1.0
    )
    print("Training Complete!")
    return model

def run_inference(image_path):
    """Runs inference using the best trained weights."""
    print("\n--- Running Inference ---")
    
    # Path to the best weights generated after training
    best_weights_path = "runs/detect/carrom_detector/weights/best.pt"
    
    if not os.path.exists(best_weights_path):
        print(f"Weights not found at {best_weights_path}. Did the model train successfully?")
        return
        
    # Load the custom trained model
    model = YOLO(best_weights_path)
    
    # Run prediction
    results = model.predict(source=image_path, save=True, conf=0.5)
    
    print(f"Inference complete! Check the 'runs/detect/predict' folder for the visual results.")

if __name__ == "__main__":
    # 1. Convert JSON to YOLO format and create dataset
    yaml_config_path = convert_to_yolo_format()
    
    # 2. Train the model
    train_model(yaml_config_path)
    
    # 3. Run inference on a sample image
    val_images = glob(f"{YOLO_DATASET_DIR}/images/val/*.jpg")
    if val_images:
        test_image = val_images[0]
        run_inference(test_image)