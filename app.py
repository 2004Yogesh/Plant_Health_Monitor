from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
from werkzeug.utils import secure_filename
import os
import google.generativeai as genai

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the trained model
model = tf.keras.models.load_model("plant_disease_model.h5")  

# Initialize Gemini AI
genai.configure(api_key="AIzaSyCaOMO4Raw2jLpIEJEkyCpoqdGjRL_zW6Y")  

def get_precautions(disease_name):
    try:
        prompt = f"""
        Provide well-structured HTML content for precautions and solutions for {disease_name}.
        Format the response with proper headings (<h2>, <h3>) and paragraphs (<p>) for each point.
        Avoid using markdown or asterisks.

        Example structure:

        <h2>Precautions Preventing Verticillium Wilt</h2>
        <h3>Resistant Varieties</h3>
        <p>Choose tomato varieties known for resistance to verticillium wilt (labeled as "V"). This is the most effective preventative measure.</p>

        <h3>Crop Rotation</h3>
        <p>Avoid planting tomatoes, potatoes, peppers, eggplants, and other susceptible plants in the same location for at least 3-4 years. This helps reduce the fungal population in the soil.</p>

        ...

        <h2>Solutions Managing Existing Infection</h2>
        <h3>No Cure</h3>
        <p>There is no cure for verticillium wilt. Management focuses on slowing the disease's progress and supporting the plant.</p>
        """
        model = genai.GenerativeModel("gemini-1.5-pro-latest")
        response = model.generate_content(prompt)
        return response.text if response else "No information available."
    except Exception as e:
        # Fallback response when API quota is exceeded or other errors occur
        return f"""
        <h2>Precautions for {disease_name}</h2>
        <p>We're currently experiencing high demand for our AI service. Here are some general precautions for plant diseases:</p>
        
        <h3>General Prevention Tips</h3>
        <p>1. Maintain proper plant spacing for good air circulation</p>
        <p>2. Water plants at the base to avoid wetting leaves</p>
        <p>3. Use disease-resistant plant varieties when available</p>
        <p>4. Practice crop rotation</p>
        <p>5. Keep garden tools clean and disinfected</p>
        
        <h3>Management Tips</h3>
        <p>1. Remove and destroy infected plant parts</p>
        <p>2. Apply appropriate fungicides or pesticides as needed</p>
        <p>3. Monitor plants regularly for early signs of disease</p>
        <p>4. Maintain proper soil health and nutrition</p>
        
        <p>For specific recommendations, please try again later or consult with a local agricultural expert.</p>
        """

# Define class labels (update these with actual class names from your dataset)
CLASS_NAMES = ['Tomato verticulium wilt', 'Cassava green mite', 'Cassava mosaic', 'Cashew red rust', 'Cashew gumosis',
              'Tomato healthy', 'Cassava brown spot', 'Cassava bacterial blight', 'Maize leaf beetle', 'Cassava healthy',
              'Maize leaf spot', 'Maize healthy', 'Tomato leaf blight', 'Cashew healthy', 'Cashew leaf miner',
               'Tomato septoria leaf spot', 'Maize leaf blight',
              'Cashew anthracnose', 'Tomato leaf curl', 'Maize fall armyworm']  

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"})
    
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    
    # Load and preprocess the image
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))  # Adjust size if needed
    img = img / 255.0  # Normalize
    img = np.expand_dims(img, axis=[0, -1])  # Add batch & channel dimensions
    
    # Make prediction
    predictions = model.predict(img)
    predicted_class = np.argmax(predictions)
    disease_name = CLASS_NAMES[predicted_class]
    
    # Get precautions and solutions from Gemini AI
    precautions = get_precautions(disease_name)
    
    return jsonify({"disease": disease_name, "precautions": precautions})

if __name__ == '__main__':
    app.run(debug=True)
