import cv2
import numpy as np
from picamera2 import Picamera2
import RPi.GPIO as GPIO
import time
import threading
import Adafruit_DHT

from gsm_module import send_sms

# ---------- configuration ----------
# sensor pins (BCM)
PIR_PIN = 4        # motion detector
SOUND_PIN = 17     # sound/vibration sensor
RAIN_PIN = 22      # rain detector (digital)
SOIL_PIN = 27      # digital output from soil sensor
GAS_PIN = 5        # digital output from gas sensor

# DHT22 temperature/humidity
DHT_PIN = 6
DHT_TYPE = Adafruit_DHT.DHT22

# actuator pins
SERVO_LEFT_PWM = 18     # PWM pin for left servo
SERVO_RIGHT_PWM = 19    # PWM pin for right servo
RELAY_LEFT = 23         # relay powering left servo
RELAY_RIGHT = 24        # relay powering right servo
LED_RELAY = 25          # relay for LED strip
BUZZER_PIN = 12         # buzzer output

# internal constants
HOLD_FRAMES = 5        # how many frames to keep last detection
ALARM_DURATION = 30    # seconds for actuators

# ---------- gpio setup ----------
GPIO.setmode(GPIO.BCM)

# inputs
GPIO.setup(PIR_PIN, GPIO.IN)
GPIO.setup(SOUND_PIN, GPIO.IN)
GPIO.setup(RAIN_PIN, GPIO.IN)
GPIO.setup(SOIL_PIN, GPIO.IN)
GPIO.setup(GAS_PIN, GPIO.IN)

# outputs
for pin in (RELAY_LEFT, RELAY_RIGHT, LED_RELAY, BUZZER_PIN):
    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, GPIO.LOW)

# servo pwm setup
GPIO.setup(SERVO_LEFT_PWM, GPIO.OUT)
GPIO.setup(SERVO_RIGHT_PWM, GPIO.OUT)
left_servo = GPIO.PWM(SERVO_LEFT_PWM, 50)   # 50Hz
right_servo = GPIO.PWM(SERVO_RIGHT_PWM, 50) # 50Hz
left_servo.start(0)
right_servo.start(0)

# ---------- helper functions ----------
def set_servo_angle(pwm, angle):
    """Move servo to the specified angle (0-180)."""
    duty = 2 + (angle / 18.0)
    pwm.ChangeDutyCycle(duty)


def read_dht():
    humidity, temperature = Adafruit_DHT.read_retry(DHT_TYPE, DHT_PIN)
    return humidity, temperature


def actuate_alarm():
    """Run servos, LED flicker and buzzer for ALARM_DURATION seconds."""
    end_time = time.time() + ALARM_DURATION

    # power the servos via relays
    GPIO.output(RELAY_LEFT, GPIO.HIGH)
    GPIO.output(RELAY_RIGHT, GPIO.HIGH)

    # simple sweep back and forth between 0 and 40
    angle = 0
    direction = 1
    while time.time() < end_time:
        # update servos
        set_servo_angle(left_servo, angle)
        set_servo_angle(right_servo, angle)

        # toggle LED and buzzer quickly to create flicker/buzz
        GPIO.output(LED_RELAY, GPIO.HIGH)
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(0.05)
        GPIO.output(LED_RELAY, GPIO.LOW)
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        time.sleep(0.05)

        angle += direction * 5
        if angle >= 40:
            angle = 40
            direction = -1
        elif angle <= 0:
            angle = 0
            direction = 1

    # turn everything off
    left_servo.ChangeDutyCycle(0)
    right_servo.ChangeDutyCycle(0)
    GPIO.output(RELAY_LEFT, GPIO.LOW)
    GPIO.output(RELAY_RIGHT, GPIO.LOW)
    GPIO.output(LED_RELAY, GPIO.LOW)
    GPIO.output(BUZZER_PIN, GPIO.LOW)


# ---------- camera / detection setup ----------
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# restrict detection to a small set of classes
DETECT_CLASSES = ["person", "bird", "animal"]

net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"size": (224, 224)}))
picam2.start()

frame_count = 0
last_boxes = []
box_timer = 0

# flag to prevent multiple overlapping alarm threads
alarm_running = False

# helper thread that performs alarm actions and clears flag

def alarm_thread():
    global alarm_running
    actuate_alarm()
    send_sms("Alert: motion+sound+bird detected")
    alarm_running = False

print("Integrated sensor/YOLO system started. Press Q to quit.")

try:
    while True:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        frame_count += 1

        # read sensors
        pir = GPIO.input(PIR_PIN)
        sound = GPIO.input(SOUND_PIN)
        rain = GPIO.input(RAIN_PIN)
        soil = GPIO.input(SOIL_PIN)
        gas = GPIO.input(GAS_PIN)
        humidity, temperature = read_dht()

        # overlay sensor values onto the video
        info = f"PIR:{pir} SOUND:{sound} RAIN:{rain} SOIL:{soil} GAS:{gas}"
        if humidity is not None and temperature is not None:
            info += f" T:{temperature:.1f}C H:{humidity:.1f}%"
        cv2.putText(frame, info, (5, 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 255, 255), 1)

        # run detection periodically
        if frame_count % 6 == 0:
            height, width, _ = frame.shape
            blob = cv2.dnn.blobFromImage(frame, 1/255.0, (224, 224), swapRB=True, crop=False)
            net.setInput(blob)
            outs = net.forward(output_layers)
            boxes = []
            for out in outs:
                for detection in out:
                    scores = detection[5:]
                    class_id = np.argmax(scores)
                    confidence = scores[class_id]
                    if confidence > 0.5 and classes[class_id] in DETECT_CLASSES:
                        cx = int(detection[0] * width)
                        cy = int(detection[1] * height)
                        w = int(detection[2] * width)
                        h = int(detection[3] * height)
                        x = int(cx - w/2)
                        y = int(cy - h/2)
                        label = classes[class_id]
                        boxes.append((x, y, w, h, label))
            if boxes:
                last_boxes = boxes
                box_timer = HOLD_FRAMES
            else:
                box_timer -= 1

        # draw boxes if still holding
        if box_timer > 0:
            for (x, y, w, h, label) in last_boxes:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 2)

        cv2.imshow("Final integrated view", cv2.resize(frame, (600, 400)))

        # trigger alarm when motion, sound and a valid target are present
        if pir and sound and box_timer > 0:
            # ensure we saw a person or bird in the held boxes
            if any(lbl in ("person","bird") for (_, _, _, _, lbl) in last_boxes):
                if not alarm_running:
                    alarm_running = True
                    threading.Thread(target=alarm_thread).start()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
    left_servo.stop()
    right_servo.stop()
    GPIO.cleanup()
