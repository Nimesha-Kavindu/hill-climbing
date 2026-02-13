
try:
    from mediapipe.tasks.python.vision import GestureRecognizer
    from mediapipe.tasks.python.vision import HandLandmarker
    print("Success: Imported GestureRecognizer and HandLandmarker")
except Exception as e:
    print("Failed import:", e)
