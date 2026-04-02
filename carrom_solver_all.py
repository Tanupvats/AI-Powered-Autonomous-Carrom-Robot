import cv2
import os
import numpy as np
import math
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
    # t > 1 means striker is placed *behind* the coin relative to the pocket
    # 0 <= u <= 1 ensures striker is placed strictly on the baseline segment
    if t > 1 and 0 <= u <= 1:
        return (int(x1 + t * (x2 - x1)), int(y1 + t * (y2 - y1)))
    return None

def calculate_best_shots(pockets, coins, baselines, striker_radius=18, coin_radius=14):
    valid_trajectories = []
    striker_path_clearance = striker_radius + coin_radius
    coin_path_clearance = coin_radius + coin_radius

    for baseline in baselines:
        b1, b2 = baseline
        for target_idx, target_coin in enumerate(coins):
            for pocket in pockets:
                # Calculate required striker position
                striker_pos = line_intersection(pocket, target_coin, b1, b2)
                if striker_pos is None: continue
                
                is_occluded = False
                # Check for occlusions against all other coins
                for obs_idx, obstacle_coin in enumerate(coins):
                    if target_idx == obs_idx: continue
                        
                    # Path 1: Coin to Pocket
                    if point_to_segment_dist(obstacle_coin, target_coin, pocket) < coin_path_clearance:
                        is_occluded = True; break
                        
                    # Path 2: Striker to Coin
                    if point_to_segment_dist(obstacle_coin, striker_pos, target_coin) < striker_path_clearance:
                        is_occluded = True; break
                
                if not is_occluded:
                    dist = np.linalg.norm(np.array(striker_pos) - np.array(target_coin)) + \
                           np.linalg.norm(np.array(target_coin) - np.array(pocket))
                    valid_trajectories.append({
                        'pocket': pocket,
                        'coin': target_coin,
                        'striker_pos': striker_pos,
                        'baseline': baseline,
                        'difficulty': dist
                    })

    valid_trajectories.sort(key=lambda x: x['difficulty'])
    return valid_trajectories

# ==========================================
# 2. PERCEPTION PIPELINE
# ==========================================

def solve_and_visualize(image_path, weights_path, target_width=800):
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

    # B. YOLO Detection (Coins and Pockets)
    print("Running YOLO deep learning perception...")
    model = YOLO(weights_path)
    # Run YOLO directly on the resized image so coordinates match perfectly
    results = model.predict(source=resized_img, conf=0.5, verbose=False)
    
    pockets = []
    coins = []
    
    boxes = results[0].boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id].lower()
        
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        
        if 'pocket' in class_name:
            pockets.append((cx, cy))
        elif 'coin' in class_name or 'queen' in class_name:
            coins.append((cx, cy))
            
    print(f"Detected {len(pockets)} pockets and {len(coins)} playable coins.")

    if len(pockets) == 4:
        board_cx, board_cy = int(np.mean([p[0] for p in pockets])), int(np.mean([p[1] for p in pockets]))
    else:
        board_cx, board_cy = target_width // 2, target_height // 2 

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

    # Filter circles and group into baselines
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
                    min_dist = dist
                    best_partner = j
                    
            if best_partner != -1:
                baselines.append((c1, valid_circles[best_partner]))
                used.add(i); used.add(best_partner)

    print(f"Extracted {len(baselines)} playing baselines.")

    # D. Trajectory Calculation
    print("Calculating optimal kinematics...")
    top_shots = calculate_best_shots(pockets, coins, baselines)
    print(f"Found {len(top_shots)} viable, unoccluded shots.")

    # ==========================================
    # 3. VISUALIZATION
    # ==========================================
    
    # Draw all baselines softly in the background
    for (pt1, pt2) in baselines:
        cv2.line(output_img, pt1, pt2, (0, 100, 0), 2)

    # Draw the top 3 shots
    colors = [(0, 255, 255), (255, 150, 0), (255, 0, 255)] # Yellow (Best), Orange (2nd), Magenta (3rd)
    for i, shot in enumerate(top_shots[:3]):
        color = colors[i]
        
        # Draw Striker Position
        cv2.circle(output_img, shot['striker_pos'], 18, (255, 255, 255), -1) # White filled striker
        cv2.circle(output_img, shot['striker_pos'], 18, color, 2)            # Colored outline
        
        # Draw Trajectory: Striker -> Coin
        cv2.line(output_img, shot['striker_pos'], shot['coin'], color, 2, cv2.LINE_AA)
        
        # Draw Trajectory: Coin -> Pocket
        cv2.line(output_img, shot['coin'], shot['pocket'], color, 2, cv2.LINE_AA)
        
        # Highlight the target coin and pocket
        cv2.circle(output_img, shot['coin'], 14, color, 3)
        cv2.circle(output_img, shot['pocket'], 25, color, 3)

        # Add text label for the shot rank
        text_pos = (shot['striker_pos'][0] - 10, shot['striker_pos'][1] - 25)
        cv2.putText(output_img, f"Shot {i+1}", text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Save output
    out_file = "kinematic_plan_output.jpg"
    cv2.imwrite(out_file, output_img)
    print(f"Success! Master plan visualized and saved as {out_file}")


if __name__ == "__main__":
    # Point this to your test image and YOLO weights
    test_img = "board/20260326_125149.jpg"
    weights = "runs/detect/carrom_detector2/weights/best.pt"
    
    solve_and_visualize(test_img, weights)