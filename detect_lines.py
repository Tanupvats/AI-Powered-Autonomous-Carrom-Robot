import cv2
import os
import numpy as np
from ultralytics import YOLO

def detect_baselines(image_path, weights_path="runs/detect/carrom_detector/weights/best.pt", target_width=800):
    if not os.path.exists(image_path):
        print(f"Error: Could not find test image at {image_path}")
        return

    # 1. Run YOLO to find Pockets (Used for Board Centering)
    print("Running YOLO inference for anchors...")
    model = YOLO(weights_path)
    results = model.predict(source=image_path, conf=0.5)
    
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    ratio = target_width / float(w)
    target_height = int(h * ratio)
    resized_img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)
    output_img = resized_img.copy()

    pockets = []
    boxes = results[0].boxes
    for box in boxes:
        class_name = model.names[int(box.cls[0])]
        if class_name.lower() == 'pocket':
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cx = int(((x1 + x2) / 2) * ratio)
            cy = int(((y1 + y2) / 2) * ratio)
            pockets.append((cx, cy))
            
    if len(pockets) == 4:
        board_cx = int(np.mean([p[0] for p in pockets]))
        board_cy = int(np.mean([p[1] for p in pockets]))
    else:
        board_cx, board_cy = target_width // 2, target_height // 2 

    # 2. Extract Red Circles via HSV Segmentation
    hsv = cv2.cvtColor(resized_img, cv2.COLOR_BGR2HSV)
    
    lower_red1 = np.array([0, 100, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 50])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)
    
    kernel = np.ones((3,3), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    red_circles = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 20 < area < 1000:
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0: continue
            
            circularity = 4 * np.pi * (area / (perimeter * perimeter))
            # Relaxed circularity to 0.55 to catch circles distorted by glare/shadows
            if 0.55 <= circularity <= 1.2:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    red_circles.append((cx, cy))

    # 3. Geometric Filtering (Isolate baseline circles from central artifacts)
    distances = [np.sqrt((c[0] - board_cx)**2 + (c[1] - board_cy)**2) for c in red_circles]
    valid_circles = []
    if distances:
        median_dist = np.median(distances)
        for i, dist in enumerate(distances):
            if abs(dist - median_dist) < (0.25 * median_dist):
                valid_circles.append(red_circles[i])

    print(f"Detected {len(valid_circles)} structurally valid baseline circles.")
    for (cx, cy) in valid_circles:
        cv2.circle(output_img, (cx, cy), 10, (0, 255, 255), 2)

    # 4. Enforce strict collinearity and find the CLOSEST valid partner
    baselines = []
    used_circles = set()
    
    for i in range(len(valid_circles)):
        if i in used_circles: continue
        
        c1 = valid_circles[i]
        best_partner = -1
        min_valid_dist = float('inf') # Optimize for the closest partner
        
        for j in range(len(valid_circles)):
            if i == j or j in used_circles: continue
            
            c2 = valid_circles[j]
            dist = np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
            
            dx = abs(c1[0] - c2[0])
            dy = abs(c1[1] - c2[1])
            
            # Tightened alignment constraint: strict horizontal or vertical
            is_horizontal = dy < 20 
            is_vertical = dx < 20
            
            # Must be aligned AND physically far enough apart to be a baseline length
            if (is_horizontal or is_vertical) and dist > (target_width * 0.3):
                # We want the closest two circles that satisfy the line constraint
                if dist < min_valid_dist:
                    min_valid_dist = dist
                    best_partner = j
                    
        if best_partner != -1:
            baselines.append((c1, valid_circles[best_partner]))
            used_circles.add(i)
            used_circles.add(best_partner)

    # 5. Draw lines
    for (pt1, pt2) in baselines:
        cv2.line(output_img, pt1, pt2, (0, 255, 0), 3)

    output_filename = "striker_lines_corrected.jpg"
    cv2.imwrite(output_filename, output_img)
    print(f"Success! {len(baselines)} precise baselines formed. Saved as '{output_filename}'")

if __name__ == "__main__":
    test_image = "board/20260326_125149.jpg" 
    weights = "runs/detect/carrom_detector2/weights/best.pt"
    detect_baselines(test_image, weights_path=weights)