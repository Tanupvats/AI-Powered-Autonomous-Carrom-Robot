import cv2
import os
import numpy as np
from ultralytics import YOLO

# ==========================================
# 1. MATHEMATICAL SOLVER FUNCTIONS
# ==========================================

def point_to_segment_dist(p, a, b):
    p, a, b = np.array(p, dtype=float), np.array(a, dtype=float), np.array(b, dtype=float)
    ab = b - a
    ap = p - a
    if np.dot(ab, ab) == 0: return np.linalg.norm(p - a)
    t = max(0, min(1, np.dot(ap, ab) / np.dot(ab, ab)))
    closest_point = a + t * ab
    return np.linalg.norm(p - closest_point)

def line_intersection(p1, p2, p3, p4):
    x1, y1 = p1; x2, y2 = p2
    x3, y3 = p3; x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if den == 0: return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den
    
    if t > 1 and 0 <= u <= 1:
        return (int(x1 + t * (x2 - x1)), int(y1 + t * (y2 - y1)))
    return None

def calculate_best_shots_for_baseline(pockets, coins, target_baseline, striker_radius=18, coin_radius=14):
    valid_trajectories = []
    striker_path_clearance = striker_radius + coin_radius
    coin_path_clearance = coin_radius + coin_radius
    b1, b2 = target_baseline
    
    for target_idx, target_coin in enumerate(coins):
        for pocket in pockets:
            striker_pos = line_intersection(pocket, target_coin, b1, b2)
            if striker_pos is None: continue
            
            is_occluded = False
            for obs_idx, obstacle_coin in enumerate(coins):
                if target_idx == obs_idx: continue
                if point_to_segment_dist(obstacle_coin, target_coin, pocket) < coin_path_clearance:
                    is_occluded = True; break
                if point_to_segment_dist(obstacle_coin, striker_pos, target_coin) < striker_path_clearance:
                    is_occluded = True; break
            
            if not is_occluded:
                dist = np.linalg.norm(np.array(striker_pos) - np.array(target_coin)) + \
                       np.linalg.norm(np.array(target_coin) - np.array(pocket))
                valid_trajectories.append({
                    'pocket': pocket,
                    'coin': target_coin,
                    'striker_pos': striker_pos,
                    'difficulty': dist
                })

    valid_trajectories.sort(key=lambda x: x['difficulty'])
    return valid_trajectories

# ==========================================
# 2. PERCEPTION PIPELINE
# ==========================================

def solve_for_left_side(image_path, weights_path, target_width=800):
    if not os.path.exists(image_path) or not os.path.exists(weights_path):
        print("Error: Missing image or weights.")
        return

    # A. Standardize Coordinate Space
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    ratio = target_width / float(w)
    target_height = int(h * ratio)
    resized_img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)
    output_img = resized_img.copy()

    # B. YOLO Detection
    print("Running YOLO deep learning perception...")
    model = YOLO(weights_path)
    results = model.predict(source=resized_img, conf=0.5, verbose=False)
    
    pockets = []
    coins = []
    
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id].lower()
        
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        
        if 'pocket' in class_name:
            pockets.append((cx, cy))
        elif 'coin' in class_name or 'queen' in class_name:
            coins.append((cx, cy))
            
    board_cx = int(np.mean([p[0] for p in pockets])) if len(pockets) == 4 else target_width // 2
    board_cy = int(np.mean([p[1] for p in pockets])) if len(pockets) == 4 else target_height // 2

    # C. Geometric Baseline Extraction
    print("Running geometric baseline extraction...")
    hsv = cv2.cvtColor(resized_img, cv2.COLOR_BGR2HSV)
    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 100, 50]), np.array([10, 255, 255])),
        cv2.inRange(hsv, np.array([160, 100, 50]), np.array([180, 255, 255]))
    )
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    red_circles = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 20 < area < 1000:
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0 and 0.55 <= (4 * np.pi * area / (perimeter**2)) <= 1.2:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    red_circles.append((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])))

    baselines = []
    if red_circles:
        distances = [np.sqrt((c[0] - board_cx)**2 + (c[1] - board_cy)**2) for c in red_circles]
        median_dist = np.median(distances)
        valid_circles = [red_circles[i] for i, d in enumerate(distances) if abs(d - median_dist) < (0.25 * median_dist)]
        
        used = set()
        for i in range(len(valid_circles)):
            if i in used: continue
            c1 = valid_circles[i]
            best_partner = -1
            min_dist = float('inf')
            for j in range(len(valid_circles)):
                if i == j or j in used: continue
                c2 = valid_circles[j]
                dist = np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
                dx, dy = abs(c1[0] - c2[0]), abs(c1[1] - c2[1])
                if (dx < 20 or dy < 20) and dist > (target_width * 0.3) and dist < min_dist:
                    min_dist, best_partner = dist, j
            if best_partner != -1:
                baselines.append((c1, valid_circles[best_partner]))
                used.add(i); used.add(best_partner)

    # D. Isolate the Left Baseline
    left_baseline = None
    min_x_avg = float('inf')
    
    for baseline in baselines:
        (x1, y1), (x2, y2) = baseline
        dx = abs(x1 - x2)
        dy = abs(y1 - y2)
        avg_x = (x1 + x2) / 2
        
        if dy > dx and avg_x < board_cx:
            if avg_x < min_x_avg:
                min_x_avg = avg_x
                left_baseline = baseline

    if left_baseline is None:
        print("Error: Could not confidently identify the Left baseline.")
        return

    # E. Trajectory Calculation
    print("Calculating optimal kinematics for the Left striker line...")
    top_shots = calculate_best_shots_for_baseline(pockets, coins, left_baseline)
    
    if not top_shots:
        print("No valid, unoccluded shots found from the Left baseline.")
        return
        
    print(f"Found {len(top_shots)} viable, unoccluded shots.")

    # ==========================================
    # 3. VISUALIZATION OF TOP 3 SHOTS
    # ==========================================
    
    # Highlight the chosen left baseline in deep blue
    cv2.line(output_img, left_baseline[0], left_baseline[1], (255, 0, 0), 4)

    # Define rendering styles for the top 3 shots (BGR format)
    # Shot 1: Bright Green, Shot 2: Cyan/Yellow, Shot 3: Orange
    styles = [
        {"color": (0, 255, 0), "label": "SHOT 1", "thickness": 3},
        {"color": (0, 255, 255), "label": "SHOT 2", "thickness": 2},
        {"color": (0, 165, 255), "label": "SHOT 3", "thickness": 2}
    ]

    # Limit to top 3 shots
    shots_to_draw = min(3, len(top_shots))
    
    # Render in reverse order so Shot 1 (the best) is drawn on top
    for i in range(shots_to_draw - 1, -1, -1):
        shot = top_shots[i]
        style = styles[i]
        color = style["color"]
        thick = style["thickness"]
        
        # Draw Ghost Striker Position
        cv2.circle(output_img, shot['striker_pos'], 18, (255, 255, 255), -1) 
        cv2.circle(output_img, shot['striker_pos'], 18, color, thick)            
        
        # Draw Trajectories
        cv2.line(output_img, shot['striker_pos'], shot['coin'], color, thick, cv2.LINE_AA)
        cv2.line(output_img, shot['coin'], shot['pocket'], color, thick, cv2.LINE_AA)
        
        # Target Highlights
        cv2.circle(output_img, shot['coin'], 14, color, thick + 1)
        cv2.circle(output_img, shot['pocket'], 25, color, thick + 1)

        # Labeling (offsetting slightly so labels don't overlap perfectly if striker positions are close)
        text_pos = (shot['striker_pos'][0] - 25, shot['striker_pos'][1] - 25 - (i * 15))
        cv2.putText(output_img, style["label"], text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    # Save output
    out_file = "left_baseline_top3_plan.jpg"
    cv2.imwrite(out_file, output_img)
    print(f"Success! Top {shots_to_draw} trajectories mapped and saved as {out_file}")

if __name__ == "__main__":
    test_img = "board/20260326_125149.jpg"
    weights = "runs/detect/carrom_detector2/weights/best.pt"
    solve_for_left_side(test_img, weights)