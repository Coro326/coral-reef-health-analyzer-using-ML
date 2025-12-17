import os
print("Starting imports...")
try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
except Exception as e:
    print(f"Failed to import tensorflow: {e}")

print("Importing custom predictor...")
try:
    from predict import CoralHealthPredictor
    print("Predictor class imported.")
except Exception as e:
    print(f"Failed to import predictor: {e}")

model_path = 'models/coral_model.h5'
print(f"Checking model path: {model_path}")
if os.path.exists(model_path):
    print("Model file exists.")
    try:
        print("Attempting to load model...")
        predictor = CoralHealthPredictor(model_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print("Model file NOT found.")
