import tensorflow as tf
import numpy as np
from PIL import Image

class CoralHealthPredictor:
    '''
    Coral Health Prediction Class
    Loads trained model and makes predictions on coral images
    '''
    
    def __init__(self, model_path='models/coral_model.h5'):
        '''Initialize predictor with trained model'''
        try:
            self.model = tf.keras.models.load_model(model_path)
            print(f"✓ Model loaded from {model_path}")
        except Exception as e:
            raise Exception(f"Error loading model: {e}")
        
        self.img_size = 224
        self.classes = ['Bleached', 'Healthy']  # Alphabetically ordered
        
        # Detailed health information for each class
        self.health_info = {
            'Healthy': {
                'status': '🟢 Healthy Coral',
                'description': 'Vibrant coral with rich colors indicating healthy zooxanthellae symbiosis. The coral is thriving and actively supporting marine biodiversity.',
                'action': '''
✓ Continue regular monitoring
✓ Maintain current water quality standards
✓ Protect from physical damage and anchoring
✓ Document for baseline ecological data
✓ Monitor for any changes in coloration
                ''',
                'color': '#10b981',
                'severity': 'low',
                'recommendations': [
                    'Schedule quarterly health assessments',
                    'Maintain water temperature below 30°C',
                    'Ensure proper water circulation',
                    'Protect from boat anchors and divers'
                ]
            },
            'Bleached': {
                'status': '🟡 Bleached Coral - Critical',
                'description': 'Coral has expelled zooxanthellae algae, appearing pale or white. This is usually caused by thermal stress, pollution, or disease. The coral is still alive but in critical condition. May recover if stressors are removed within 2-6 weeks.',
                'action': '''
⚠️ URGENT ACTION REQUIRED:
• Investigate and identify stressor source immediately
• Monitor water temperature continuously
• Check for nearby pollution sources (runoff, sewage)
• Increase monitoring frequency to daily
• Document progression with photos
• Alert marine conservation authorities
• Consider emergency intervention if severe
                ''',
                'color': '#f59e0b',
                'severity': 'high',
                'recommendations': [
                    'URGENT: Identify and remove stressor within 48 hours',
                    'Monitor water parameters daily (temp, pH, salinity)',
                    'Document with photographs every 2-3 days',
                    'Check for disease or pest presence',
                    'Coordinate with marine conservation teams',
                    'Implement shading if temperature-related'
                ]
            }
        }
    
    def preprocess_image(self, image):
        '''Preprocess image for model prediction'''
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size
        img_resized = image.resize((self.img_size, self.img_size))
        
        # Convert to array
        img_array = np.array(img_resized)
        
        # Normalize pixel values
        img_normalized = img_array / 255.0
        
        # Add batch dimension
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        return img_batch
    
    def predict(self, image):
        '''
        Make prediction on coral image
        
        Args:
            image: PIL Image object
            
        Returns:
            dict: Prediction results with class, confidence, and health info
        '''
        # Preprocess image
        processed_img = self.preprocess_image(image)
        
        # Make prediction
        predictions = self.model.predict(processed_img, verbose=0)
        
        # Get probabilities
        class_probabilities = predictions[0]
        predicted_idx = np.argmax(class_probabilities)
        predicted_class = self.classes[predicted_idx]
        confidence = class_probabilities[predicted_idx] * 100
        
        # Create probability dictionary
        all_probabilities = {
            self.classes[i]: float(class_probabilities[i] * 100)
            for i in range(len(self.classes))
        }
        
        # Get health information
        health_info = self.health_info[predicted_class]
        
        return {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_probabilities': all_probabilities,
            'health_info': health_info
        }
    
    def predict_batch(self, images):
        '''Predict multiple images at once'''
        results = []
        for img in images:
            results.append(self.predict(img))
        return results

# Test function
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        print("Example: python predict.py test_coral.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    try:
        # Load predictor
        predictor = CoralHealthPredictor()
        
        # Load and predict image
        image = Image.open(image_path)
        result = predictor.predict(image)
        
        # Print results
        print("\n" + "="*60)
        print("CORAL HEALTH PREDICTION")
        print("="*60)
        print(f"\nPrediction: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"\nStatus: {result['health_info']['status']}")
        print(f"\nDescription:")
        print(result['health_info']['description'])
        print(f"\nRecommended Action:")
        print(result['health_info']['action'])
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"Error: {e}")