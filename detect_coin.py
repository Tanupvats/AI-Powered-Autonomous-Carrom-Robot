import cv2
import os
from ultralytics import YOLO

def visualize_detections(image_path, weights_path="runs/detect/carrom_detector/weights/best.pt", target_width=800):
    """
    Loads a trained YOLOv8 model, runs inference on an image, 
    resizes the output to be smaller, and saves the annotated result to disk.
    """
    if not os.path.exists(weights_path):
        print(f"Error: Could not find trained weights at {weights_path}")
        print("Make sure you have successfully completed the training step first.")
        return
        
    if not os.path.exists(image_path):
        print(f"Error: Could not find test image at {image_path}")
        return

    print(f"Loading model from {weights_path}...")
    model = YOLO(weights_path)

    print(f"Running inference on {image_path}...")
    # Run inference (conf=0.5 sets the confidence threshold to 50%)
    results = model.predict(source=image_path, conf=0.5)

    # YOLOv8's predict returns a list of Result objects (one per image)
    for i, result in enumerate(results):
        # result.plot() automatically draws the bounding boxes, labels, and confidences.
        # We explicitly set a smaller line_width and font_size to prevent the 
        # text from looking oversized when the high-res image is scaled down.
        annotated_frame = result.plot(line_width=3, font_size=4)

        # --- RESIZE THE IMAGE ---
        # Get original dimensions
        h, w = annotated_frame.shape[:2]
        
        # Calculate new dimensions keeping the aspect ratio
        ratio = target_width / float(w)
        target_height = int(h * ratio)
        
        # Resize using cv2
        resized_frame = cv2.resize(annotated_frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

        # Save the resized image
        output_filename = f"detected_output_{i}.jpg"
        cv2.imwrite(output_filename, resized_frame)
        
        print(f"Success! Annotated image saved as '{output_filename}' (Resized to {target_width}x{target_height})")

if __name__ == "__main__":
    # Point this to any test image you want to visualize
    test_image = "board/20260326_125149.jpg" 
    
    # Path to your weights
    weights = "runs/detect/carrom_detector2/weights/best.pt"
    
    # You can change target_width to make the output image smaller or larger
    visualize_detections("board", weights_path=weights, target_width=800)