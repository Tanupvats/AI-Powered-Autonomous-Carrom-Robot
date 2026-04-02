# AI-Powered Autonomous Carrom Robot

This project implements an end-to-end robotic system capable of perceiving a physical carrom board, calculating optimal shot trajectories, and executing them using a motorized mechanical arm. By combining **Deep Learning (YOLOv8)** with **Classical Computer Vision (OpenCV)** and **Embedded Systems (Arduino)**, the robot achieves high-precision autonomous gameplay.

-----
<table width="90%" align="center" style="table-layout: fixed;">
  <thead>
    <tr>
      <th align="center" style="font-size: 12px;">Step 1: YOLO Detection</th>
      <th align="center" style="font-size: 12px;">Step 2: Baseline Extraction</th>
      <th align="center" style="font-size: 12px;">Step 3: Global Kinematics</th>
      <th align="center" style="font-size: 12px;">Step 4: Left Side Target</th>
      <th align="center" style="font-size: 12px;">Step 5: Left Top 3 Shots</th>
      <th align="center" style="font-size: 12px;">Step 6: Right Top 3 Shots</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="detected_output_0.jpg" width="100%" alt="Object Detection"></td>
      <td><img src="striker_lines_corrected.jpg" width="100%" alt="Baselines"></td>
      <td><img src="kinematic_plan_output.jpg" width="100%" alt="Global Plan"></td>
      <td><img src="left_baseline_plan.jpg" width="100%" alt="Left Optimal"></td>
      <td><img src="left_baseline_top3_plan.jpg" width="100%" alt="Left Options"></td>
      <td><img src="right_baseline_top3_plan.jpg" width="100%" alt="Right Options"></td>
    </tr>
  </tbody>
</table>

##  System Architecture

![Architecture](system_architecture.png)]()

The project is structured into a modular 5-layer architecture to ensure clean separation between perception, logic, and physical actuation:

1.  **Perception Layer:** Live webcam capture and object detection.
2.  **Geometric Layer:** Extraction of striker lines (baselines) and board orientation.
3.  **Kinematic Solver:** Ray-tracing and occlusion-aware trajectory planning.
4.  **Dynamics Layer:** Translation of pixel coordinates into motor run-times.
5.  **Actuation Layer:** Arduino-controlled movement and striking.

-----

##  Perception & Kinematic Pipeline

##  Object Detection Training

![Training](training.gif)]()

### 1\. Object Detection (YOLOv8)

The "Brain" utilizes a custom-trained YOLOv8 model to identify pockets (anchors), coins (targets/obstacles), and the Queen.

![coin_detection](detected_output_0.jpg)]()

### 2\. Geometric Baseline Extraction

Using HSV color segmentation and circularity filtering, the system isolates the red baseline circles. It then groups them to identify the valid striker lines.

![Stricker_line_detection](striker_lines_corrected.jpg)]()

### 3\. Global Kinematic Planning

The solver evaluates every possible pocket-coin pair across all four baselines, checking for path occlusions and ranking shots by difficulty.

![Shot_selection_all_lines](kinematic_plan_output.jpg)]()

### 4\. Specialized Side Analysis

The system can be constrained to a single operational side (Left or Right) depending on the robot's physical mounting position.

| Left Side Optimal Plan | Right Side Optimal Plan |
| :---: | :---: |
| ![Left Side Plan](left_baseline_top3_plan.jpg) | ![Right Side Plan](right_baseline_top3_plan.jpg) |
| *Top 3 shots for Left-side actuator* | *Top 3 shots for Right-side actuator* |

-----

##  Hardware Integration

The physical robot consists of two primary components controlled by an **L298N H-Bridge Driver** and an **Arduino Uno**.

  * **Positioning:** A high-torque **BO (Battery Operated) Gear Motor** moves the arm linearly along the rail.
  * **Striking:** An **Automotive Central Locking Actuator** provides a high-velocity punch to execute the shot.

*Figure 4: BO Motor (Yellow) and Automotive Actuator (Black) assembly.*

### Dynamics Translation

Since the BO motor operates in an open-loop system, the Python "Brain" calculates linear travel time ($t$) based on a pre-calibrated velocity ($v$):
$$t_{ms} = \frac{d_{physical}}{v_{measured}} \times 1000$$

-----

##  Software Stack

  * **Python 3.x:** Primary logic, perception, and math solver.
  * **YOLOv8:** Object detection and classification.
  * **OpenCV:** Image preprocessing and geometric feature extraction.
  * **Arduino (C++):** Low-level motor control and serial command parsing.
  * **PySerial:** Communication bridge between PC and Microcontroller.

-----

##  Installation & Usage

1.  **Hardware:** Wire the L298N driver to the Arduino pins (5, 6, 7, 8, 9) and connect your high-current power source.
2.  **Firmware:** Upload the `CarromFirmware.ino` to your Arduino.
3.  **Environment:** \`\`\`bash
    pip install ultralytics opencv-python pyserial numpy
    ```
    ```
4.  **Run:** Execute the master script. You will be prompted to either flash the firmware or proceed directly to the live webcam shot calculation.
    ```bash
    python main_hardware.py
    ```

##  Troubleshooting: BO Motor Calibration

### The Calibration Procedure

To find the exact value for `MEASURED_VELOCITY_MM_PER_SEC` in your `main_hardware.py` script, follow these steps:

1.  **Mark the Rail:** Place two physical marks on your mechanical rail at a known distance (e.g., $D = 400\text{mm}$).
2.  **Home the Arm:** Move the arm to the first mark.
3.  **Run a Timed Test:** Use a simple Arduino sketch to run the motor at your chosen `motorSpeed` (e.g., 200 PWM) for a fixed duration, such as 3 seconds.
4.  **Measure the Result:** Measure the actual physical distance ($D_{actual}$) the arm traveled.

### Mathematical Derivation

To calculate your velocity constant, use the following linear kinematic formula:

$$v = \frac{D_{actual}}{T_{test}}$$

**Example:**
If your arm travels **360mm** in **3 seconds**, your velocity is:
$$v = \frac{360\text{mm}}{3\text{s}} = 120\text{mm/s}$$



### Pro-Tips for High Precision

* **Battery Voltage:** Always calibrate with a fully charged battery. As voltage drops, your velocity $v$ will decrease, leading to undershot placements. Consider using a **voltage regulator** to keep the input to the L298N constant.
* **PWM Consistency:** Ensure the `motorSpeed` value in your Arduino C++ code matches the speed used during your calibration test.
* **Friction Management:** Apply a dry lubricant (like PTFE spray) to your rails. This reduces "stiction" and ensures the motor reaches its top speed almost instantaneously.
* **The "Homing" Factor:** Always ensure the arm starts from the exact same physical end-stop before every shot to prevent "coordinate drift" over multiple rounds.

---
