import os
import numpy as np
import requests
from io import BytesIO
from keras.models import load_model
from keras.preprocessing import image
from langchain.tools import tool


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../model/plant_disease_prediction_model.h5")


try:
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    exit(1)

class_indices = {
    0: "Apple - Apple Scab", 1: "Apple - Black Rot", 2: "Apple - Cedar Rust", 3: "Apple - Healthy",
    4: "Blueberry - Healthy", 5: "Cherry - Powdery Mildew", 6: "Cherry - Healthy",
    7: "Corn - Cercospora Leaf Spot", 8: "Corn - Common Rust", 9: "Corn - Northern Leaf Blight",
    10: "Corn - Healthy", 11: "Grape - Black Rot", 12: "Grape - Esca (Black Measles)",
    13: "Grape - Leaf Blight (Isariopsis)", 14: "Grape - Healthy",
    15: "Orange - Huanglongbing (Citrus Greening)", 16: "Peach - Bacterial Spot", 17: "Peach - Healthy",
    18: "Pepper - Bacterial Spot", 19: "Pepper - Healthy", 20: "Potato - Early Blight",
    21: "Potato - Late Blight", 22: "Potato - Healthy", 23: "Raspberry - Healthy",
    24: "Soybean - Healthy", 25: "Squash - Powdery Mildew", 26: "Strawberry - Leaf Scorch",
    27: "Strawberry - Healthy", 28: "Tomato - Bacterial Spot", 29: "Tomato - Early Blight",
    30: "Tomato - Late Blight", 31: "Tomato - Leaf Mold", 32: "Tomato - Septoria Leaf Spot",
    33: "Tomato - Two-Spotted Spider Mite", 34: "Tomato - Target Spot",
    35: "Tomato - Yellow Leaf Curl Virus", 36: "Tomato - Mosaic Virus", 37: "Tomato - Healthy"
}


def load_and_preprocess_image(image_url, target_size=(224, 224)):
    try:
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()  
        img = image.load_img(BytesIO(response.content), target_size=target_size)
        
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  
        img_array = img_array.astype('float32') / 255.0 
        
        return img_array
    except requests.exceptions.RequestException as e:
        return f"⚠️ Error loading image: {e}"

def predict_disease(image_url: str) -> str:
    try:
      
        preprocessed_img = load_and_preprocess_image(image_url)
        if isinstance(preprocessed_img, str):
           
            return f"❌ Error processing image: {preprocessed_img}"

        
        predictions = model.predict(preprocessed_img)[0]
        top_index = np.argmax(predictions)
        top_probability = round(predictions[top_index] * 100, 2)
        predicted_class = class_indices[top_index]

       
        return (
            f"🌿 Prediction Result:\n"
            f"📌 Disease: {predicted_class}\n"
            f"📈 Confidence: {top_probability}%"
        )

    except Exception as e:
        return f"❌ An unexpected error occurred during prediction: {str(e)}"



@tool
def detect_disease_tool(image_url: str) -> str:
    """Detects plant diseases from leaf images. Provide an image URL."""
    return predict_disease(image_url)

# Example usage
if __name__ == "__main__":
    image_url = "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcS757GIMPohK2lNwu_5xCCQwjoqwJZOotAo9BQ2ApW67vwocJg5zfs1zQYirEi_1KvyFyg&usqp=CAU"
    result = predict_disease(image_url)
    print(result)