import cv2
import os
import numpy as np
import serial
import time
import subprocess
import sys
from ultralytics import YOLO


from carrom_solver import calculate_best_shots_for_baseline


MEASURED_VELOCITY_MM_PER_SEC = 120.0  # CALIBRATE THIS PHYSICALLY
BASELINE_PHYSICAL_MM = 470.0

SERIAL_PORT = 'COM3' 
BAUD_RATE = 115200
CAMERA_INDEX = 0 # Usually 0 for built-in/default USB webcam. Change to 1 or 2 if using external.

# ==========================================
# 3. FIRMWARE DEPLOYMENT MODULE
# ==========================================
def flash_arduino_firmware(com_port, sketch_path, fqbn="arduino:avr:uno"):
    print(f"\n--- INITIATING FIRMWARE FLASH TO {com_port} ---")
    print("Warning: This will take 15-30 seconds...")
    
    print("Compiling C++ binary...")
    compile_cmd = ["arduino-cli", "compile", "--fqbn", fqbn, sketch_path]
    if subprocess.run(compile_cmd, capture_output=True, text=True).returncode != 0:
        print("COMPILATION FAILED!"); sys.exit(1)
        
    print("Uploading to flash memory...")
    upload_cmd = ["arduino-cli", "upload", "-p", com_port, "--fqbn", fqbn, sketch_path]
    if subprocess.run(upload_cmd, capture_output=True, text=True).returncode != 0:
        print("UPLOAD FAILED!"); sys.exit(1)
        
    print("Firmware successfully permanently flashed. Rebooting board...")
    time.sleep(3) 


def calculate_bo_motor_movement(start_pixel, target_pixel, baseline_pixels, baseline_mm, motor_speed_mm_per_sec):
    start_px, target_px = np.array(start_pixel, dtype=float), np.array(target_pixel, dtype=float)
    dist_pixels = np.linalg.norm(target_px - start_px)
    
    travel_dist_mm = dist_pixels * (baseline_mm / float(baseline_pixels))
    travel_time_ms = int(round((travel_dist_mm / motor_speed_mm_per_sec) * 1000))
    
    direction = "FORWARD" if target_px[1] > start_px[1] else "BACKWARD"
    return {"distance_mm": round(travel_dist_mm, 2), "run_time_ms": travel_time_ms, "direction": direction}

def execute_physical_shot(arduino_serial, command_data):
    time_payload = command_data['run_time_ms'] if command_data['direction'] == 'FORWARD' else -command_data['run_time_ms']
    
    if arduino_serial is None:
        print(f"\n[SIMULATION] >> Sending MOVE:{time_payload}")
        print("[SIMULATION] >> Sending STRIKE")
        return

    move_cmd = f"MOVE:{time_payload}\n"
    print(f"\n>> Sending to Arduino: {move_cmd.strip()}")
    arduino_serial.write(move_cmd.encode())
    
    time.sleep((command_data['run_time_ms'] / 1000.0) + 0.5)
    
    print(">> Sending to Arduino: STRIKE")
    arduino_serial.write(b"STRIKE\n")
    time.sleep(1) 


def capture_webcam_frame(cam_index=0):
    """
    Opens the webcam, allows optics to stabilize, captures one frame, and closes the stream.
    """
    print(f"\nInitializing optical sensor on Camera Index {cam_index}...")
    cap = cv2.VideoCapture(cam_index)
    
    if not cap.isOpened():
        print(f"Error: Could not access Camera Index {cam_index}. Check physical connection.")
        return None

    # Optional: Force high resolution if your webcam supports it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    print("Warming up auto-exposure and auto-focus algorithms...")
    # Read and discard the first 30 frames to let the sensor converge
    for _ in range(30):
        cap.read()
        time.sleep(0.01)

    # Capture the actual pristine frame
    ret, frame = cap.read()
    
    # Immediately release hardware resources
    cap.release()

    if not ret:
        print("Error: Sensor failed to return a valid optical matrix.")
        return None

    print("Optical capture successful.")
    return frame


def run_robot_left_side(arduino_serial, weights_path, camera_index=0, target_width=800):
    
    # --- LIVE PERCEPTION ---
    img = capture_webcam_frame(camera_index)
    if img is None:
        return

    h, w = img.shape[:2]
    ratio = target_width / float(w)
    target_height = int(h * ratio)
    resized_img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)
    output_img = resized_img.copy()

    print("1. Running YOLO perception on live frame...")
    model = YOLO(weights_path)
    results = model.predict(source=resized_img, conf=0.5, verbose=False)
    
    pockets, coins = [], []
    for box in results[0].boxes:
        class_name = model.names[int(box.cls[0])].lower()
        cx, cy = int((box.xyxy[0][0] + box.xyxy[0][2]) / 2), int((box.xyxy[0][1] + box.xyxy[0][3]) / 2)
        if 'pocket' in class_name: pockets.append((cx, cy))
        elif 'coin' in class_name or 'queen' in class_name: coins.append((cx, cy))
            
    board_cx = int(np.mean([p[0] for p in pockets])) if len(pockets) == 4 else target_width // 2
    board_cy = int(np.mean([p[1] for p in pockets])) if len(pockets) == 4 else target_height // 2

    print("2. Extracting baselines geometrically...")
    hsv = cv2.cvtColor(resized_img, cv2.COLOR_BGR2HSV)
    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 100, 50]), np.array([10, 255, 255])),
        cv2.inRange(hsv, np.array([160, 100, 50]), np.array([180, 255, 255]))
    )
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_circles = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 20 < area < 1000:
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0 and 0.55 <= (4 * np.pi * area / (perimeter**2)) <= 1.2:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    valid_circles.append((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])))

    baselines = []
    used = set()
    for i, c1 in enumerate(valid_circles):
        if i in used: continue
        best_partner, min_dist = -1, float('inf')
        for j, c2 in enumerate(valid_circles):
            if i == j or j in used: continue
            dist = np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
            if (abs(c1[0] - c2[0]) < 20 or abs(c1[1] - c2[1]) < 20) and dist > (target_width * 0.3) and dist < min_dist:
                min_dist, best_partner = dist, j
        if best_partner != -1:
            baselines.append((c1, valid_circles[best_partner]))
            used.update([i, best_partner])

    # --- ISOLATE LEFT BASELINE ---
    left_baseline = None
    min_x_avg = float('inf')
    for baseline in baselines:
        (x1, y1), (x2, y2) = baseline
        if abs(y1 - y2) > abs(x1 - x2) and (x1 + x2)/2 < board_cx:
            if (x1 + x2)/2 < min_x_avg:
                min_x_avg = (x1 + x2)/2
                left_baseline = baseline

    if not left_baseline:
        print("Error: Left baseline not found. Check lighting and red mask thresholds.")
        # Save the failed frame for debugging
        cv2.imwrite("failed_webcam_capture.jpg", output_img)
        return

    # Deterministic physical homing
    left_baseline = sorted(left_baseline, key=lambda pt: pt[1])
    arm_home_position = left_baseline[0]
    baseline_length_px = np.linalg.norm(np.array(left_baseline[0]) - np.array(left_baseline[1]))

    # --- KINEMATICS SOLVER ---
    print("3. Calculating trajectories via imported kinematic engine...")
    top_shots = calculate_best_shots_for_baseline(pockets, coins, left_baseline)
    
    if not top_shots:
        print("No valid, unoccluded shots found.")
        return
        
    best_shot = top_shots[0]
    
    # --- MOTOR DYNAMICS ---
    print("4. Computing physical motor parameters...")
    motor_command = calculate_bo_motor_movement(
        start_pixel=arm_home_position,
        target_pixel=best_shot['striker_pos'],
        baseline_pixels=baseline_length_px,
        baseline_mm=BASELINE_PHYSICAL_MM,
        motor_speed_mm_per_sec=MEASURED_VELOCITY_MM_PER_SEC
    )
    
    print(f"   -> Required Travel: {motor_command['distance_mm']} mm")
    print(f"   -> Motor Execution Time: {motor_command['run_time_ms']} ms")

    # --- HARDWARE EXECUTION ---
    print("5. Firing sequence initiated...")
    execute_physical_shot(arduino_serial, motor_command)
    
    # --- VISUALIZATION RECORDING ---
    # Draw the path on the captured frame to verify what the robot just did
    color = (0, 255, 255)
    cv2.line(output_img, left_baseline[0], left_baseline[1], (255, 0, 0), 4)
    cv2.circle(output_img, best_shot['striker_pos'], 18, (255, 255, 255), -1) 
    cv2.circle(output_img, best_shot['striker_pos'], 18, color, 2)            
    cv2.line(output_img, best_shot['striker_pos'], best_shot['coin'], color, 2, cv2.LINE_AA)
    cv2.line(output_img, best_shot['coin'], best_shot['pocket'], color, 2, cv2.LINE_AA)
    
    out_file = "last_executed_shot.jpg"
    cv2.imwrite(out_file, output_img)
    print(f"Shot Complete. Trajectory recorded to {out_file}")


if __name__ == "__main__":
    weights = "runs/detect/carrom_detector2/weights/best.pt"
    
    # 1. Ask about firmware update BEFORE grabbing the COM port
    update_fw = input("Do you need to flash the Arduino C++ firmware? (y/N): ")
    if update_fw.lower() == 'y':
        firmware_folder = "./CarromFirmware" 
        flash_arduino_firmware(SERIAL_PORT, firmware_folder)
    else:
        print("Skipping flash. Relying on Arduino's non-volatile memory.")

    # 2. Establish live connection to the Spinal Cord
    print(f"\nEstablishing serial link to {SERIAL_PORT}...")
    try:
        arduino_conn = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2) 
        print("Serial link active. Hardware is armed.")
    except Exception as e:
        print(f"WARNING: Serial connection failed. Booting in SIMULATION MODE. Error: {e}")
        arduino_conn = None

    # 3. Request user to set the physical arm to HOME
    input("\n[ACTION REQUIRED] Push the mechanical arm to the physical HOME limit switch. Press ENTER when ready to shoot...")

    # 4. Run the Brain (passing camera index instead of static image path)
    run_robot_left_side(arduino_conn, weights, camera_index=CAMERA_INDEX)