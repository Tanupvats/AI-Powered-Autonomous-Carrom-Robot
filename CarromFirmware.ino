// ==========================================
// CARROM ROBOT - HARDWARE CONTROLLER
// Receives commands from Python Vision Pipeline
// ==========================================

// --- BO Motor Pins (Connect to L298N IN1, IN2, ENA) ---
const int motorIn1 = 5;
const int motorIn2 = 6;
const int motorENA = 9; // Must be a PWM pin for speed control

// --- Actuator Pins (Connect to L298N IN3, IN4) ---
const int actIn3 = 7;
const int actIn4 = 8;

// --- Tuning Variables ---
// Motor speed (0 to 255). Lower this if the BO motor moves too fast to measure accurately.
const int motorSpeed = 200; 
// How many milliseconds to power the actuator. Central locking actuators are very fast.
const int strikePulseMs = 80; 

void setup() {
  // Start serial communication. This MUST match the baud rate in Python (115200)
  Serial.begin(115200);
  
  // Configure all control pins as outputs
  pinMode(motorIn1, OUTPUT);
  pinMode(motorIn2, OUTPUT);
  pinMode(motorENA, OUTPUT);
  pinMode(actIn3, OUTPUT);
  pinMode(actIn4, OUTPUT);

  // Ensure everything is completely off on startup
  stopMotor();
  relaxActuator();
  
  Serial.println("Arduino initialized. Waiting for Python commands...");
}

void loop() {
  // Check if Python has sent a message over the USB cable
  if (Serial.available() > 0) {
    // Read the message until the newline character (\n)
    String command = Serial.readStringUntil('\n');
    command.trim(); // Clean up any stray spaces or carriage returns
    
    // Parse the command
    if (command.startsWith("MOVE:")) {
      // Extract the number after "MOVE:"
      long timeToMove = command.substring(5).toInt();
      
      if (timeToMove > 0) {
        moveForward(timeToMove);
      } else if (timeToMove < 0) {
        // Use abs() to convert negative time to positive time for the delay
        moveBackward(abs(timeToMove)); 
      }
    } 
    else if (command == "STRIKE") {
      fireStriker();
    }
  }
}

// ==========================================
// HARDWARE CONTROL FUNCTIONS
// ==========================================

void moveForward(long durationMs) {
  analogWrite(motorENA, motorSpeed);
  digitalWrite(motorIn1, HIGH);
  digitalWrite(motorIn2, LOW);
  
  delay(durationMs); // Keep power on for the requested milliseconds
  
  stopMotor();
}

void moveBackward(long durationMs) {
  analogWrite(motorENA, motorSpeed);
  // Reverse the polarity to spin the motor backward
  digitalWrite(motorIn1, LOW);
  digitalWrite(motorIn2, HIGH);
  
  delay(durationMs);
  
  stopMotor();
}

void stopMotor() {
  digitalWrite(motorIn1, LOW);
  digitalWrite(motorIn2, LOW);
  analogWrite(motorENA, 0);
}

void fireStriker() {
  // 1. PUSH OUT (Fire the striker)
  // If your actuator pulls IN instead of pushes OUT, swap HIGH and LOW here.
  digitalWrite(actIn3, HIGH);
  digitalWrite(actIn4, LOW);
  delay(strikePulseMs); // Quick burst of power
  
  // 2. PULL IN (Retract the striker immediately)
  digitalWrite(actIn3, LOW);
  digitalWrite(actIn4, HIGH);
  delay(strikePulseMs); 
  
  // 3. RELAX (Cut power to the actuator so it doesn't overheat and burn out)
  relaxActuator();
}

void relaxActuator() {
  digitalWrite(actIn3, LOW);
  digitalWrite(actIn4, LOW);
}