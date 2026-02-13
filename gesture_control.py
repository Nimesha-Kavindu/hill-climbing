
import cv2
import os
os.environ['GLOG_minloglevel'] = '2' # Suppress Mediapipe/TF warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import mediapipe as mp
import pyautogui
import time
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import GestureRecognizer, GestureRecognizerOptions, GestureRecognizerResult, RunningMode

MODEL_PATH = 'gesture_recognizer.task'

current_action = "STOP" # STOP, ACCELERATE, BRAKE

def print_result(result: GestureRecognizerResult, output_image: mp.Image, timestamp_ms: int):
    global current_action
    
    if result.gestures:
        # Get the top gesture
        top_gesture = result.gestures[0][0]
        gesture_name = top_gesture.category_name
        score = top_gesture.score
        
        # print(f"Gesture: {gesture_name} ({score:.2f})")

        if gesture_name == "Open_Palm":
            if current_action != "ACCELERATE":
                pyautogui.keyUp('left')
                pyautogui.keyDown('right')
                current_action = "ACCELERATE"
                print("Action: ACCELERATE (Open Palm)")
        elif gesture_name == "Closed_Fist":
            if current_action != "BRAKE":
                pyautogui.keyUp('right')
                pyautogui.keyDown('left')
                current_action = "BRAKE"
                print("Action: BRAKE (Closed Fist)")
        else:
            if current_action != "STOP":
                pyautogui.keyUp('right')
                pyautogui.keyUp('left')
                current_action = "STOP"
                print(f"Action: STOP (Gesture: {gesture_name})")
    else:
        if current_action != "STOP":
            pyautogui.keyUp('right')
            pyautogui.keyUp('left')
            current_action = "STOP"
            print("Action: STOP (No hand detected)")

options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.LIVE_STREAM,
    result_callback=print_result)

print("Starting Gesture Control (New API)...")
print("Open Palm -> Accelerate (Right Arrow)")
print("Closed Fist -> Brake (Left Arrow)")
print("Press 'q' to quit.")

with GestureRecognizer.create_from_options(options) as recognizer:
    cap = cv2.VideoCapture(0)
    
    while True:
        success, frame = cap.read()
        if not success:
            continue
            
        frame = cv2.flip(frame, 1)
        # Convert to Mediapipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        
        # Recognize async
        recognizer.recognize_async(mp_image, time.time_ns() // 1_000_000)
        
        # Display feedback on frame (Note: current_action is updated by callback)
        cv2.putText(frame, f"Action: {current_action}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Gesture Control', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    # Cleanup keys
    pyautogui.keyUp('right')
    pyautogui.keyUp('left')
    print("Exited.")
