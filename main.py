from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import time
from PIL import Image

app = Flask(__name__)

# Load the trained model
model = load_model('models/model.h5')

# Set upload folder inside static so the uploaded MRI can be displayed
UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Define image size (VGG16 model expects 128x128 based on verification check)
IMG_SIZE = (128, 128)

# 4 class labels
CLASSES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', prediction_made=False)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', prediction_made=False, error='No file part in the request.')
    
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', prediction_made=False, error='No selected file.')
    
    allowed_extensions = ('.png', '.jpg', '.jpeg', '.jfif', '.webp', '.bmp', '.tiff', '.tif')
    if file and file.filename.lower().endswith(allowed_extensions):
        try:
            # We save the file with a fixed name to avoid accumulating uploaded files,
            # and use a timestamp cache-buster in the HTML to show the correct image.
            filename = 'temp_mri.png'
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Use Pillow to open the image, convert to RGB, and save as PNG.
            # This handles formats like WEBP, BMP, and TIFF and converts them for browser display.
            img_pil = Image.open(file.stream).convert('RGB')
            img_pil.save(filepath, format='PNG')
            
            # Preprocess image
            img = load_img(filepath, target_size=IMG_SIZE)
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, border_mode=None) if False else np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0  # Normalize pixel values
            
            # Make prediction
            predictions = model.predict(img_array)
            probs = predictions[0]
            predicted_class = np.argmax(probs)
            confidence = probs[predicted_class] * 100
            result = CLASSES[predicted_class]
            
            # Create probability list for progress bars
            class_probs = []
            for i, cls_name in enumerate(CLASSES):
                class_probs.append({
                    'class_name': cls_name,
                    'prob': round(float(probs[i] * 100), 2)
                })
            
            # Timestamp for cache busting the image display
            timestamp = int(time.time())
            
            return render_template(
                'index.html', 
                prediction_made=True, 
                result=result, 
                confidence=f'{confidence:.2f}', 
                class_probs=class_probs,
                image_url=url_for('static', filename='uploads/' + filename),
                timestamp=timestamp
            )
        except Exception as e:
            return render_template('index.html', prediction_made=False, error=f'Error processing image: {str(e)}')
    else:
        return render_template('index.html', prediction_made=False, error='Invalid file type. Supported formats: PNG, JPG, JPEG, JFIF, WEBP, BMP, TIFF.')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
