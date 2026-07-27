import numpy as np
import pickle
import tkinter as tk
from tkinter import filedialog, Label, Button
import cv2
from skimage.feature import graycomatrix, graycoprops
import os

# Define the label map based on folder names
label_map = {'blast': 0, 'blight': 1, 'tungro': 2}
class_names = ['blast', 'blight', 'tungro']

def preprocess_image(image):
    # Resize image to 256x256 pixels
    return cv2.resize(image, (256, 256))

def apply_hsv_segmentation(image):
    # Convert to HSV color space
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Define green color range
    lower_green = np.array([10, 40, 40])
    upper_green = np.array([80, 255, 255])

    # Create a mask
    mask = cv2.inRange(hsv_image, lower_green, upper_green)

    # Apply mask to the original image
    segmented_image = cv2.bitwise_and(image, image, mask=mask)

    return segmented_image

def extract_color_features(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Extract mean and standard deviation for each HSV channel
    h_values = hsv_image[:, :, 0]
    s_values = hsv_image[:, :, 1]
    v_values = hsv_image[:, :, 2]

    color_features = np.array([ 
        np.mean(h_values), np.std(h_values),
        np.mean(s_values), np.std(s_values),
        np.mean(v_values), np.std(v_values)
    ])
    return color_features

def extract_texture_features(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    distances = [1, 2, 3, 4, 5, 6]

    glcm = graycomatrix(gray_image, distances=distances, angles=angles, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    energy = graycoprops(glcm, 'energy').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
    entropy = -np.sum(glcm * np.log(glcm + 1e-10))

    texture_features = np.array([contrast, correlation, energy, homogeneity, dissimilarity, entropy])
    return texture_features

def extract_features(image):
    color_features = extract_color_features(image)
    texture_features = extract_texture_features(image)
    features = np.hstack([color_features, texture_features])
    return features

def predict_image_class(image_path, model):
    image = cv2.imread(image_path)
    preprocessed_image = preprocess_image(image)
    segmented_image = apply_hsv_segmentation(preprocessed_image)
    features = extract_features(segmented_image)
    
    # Predict using the model
    prediction = model.predict([features])
    predic= class_names[prediction]
    
    return predic, segmented_image

def load_model(model_path):
    with open(model_path, 'rb') as file:
        model = pickle.load(file)
    return model

def upload_and_predict(model):
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        # Get the folder name to determine the label
        folder_name = os.path.basename(os.path.dirname(file_path))  # Get the folder name where the image is located
        if folder_name in label_map:
            image_label = folder_name
        else:
            image_label = 'Unknown'  # In case folder name does not match any label map
            
        prediction, segmented_image = predict_image_class(file_path, model)
        predicted_class = class_names[prediction]  # Use class_names for prediction
        print("Predicted Index:", prediction)
        print(f"Label of Image: {image_label}")
        
        # Display prediction
        result_label.config(text=f"Diprediksi daun padi penyakit: {predicted_class}")

        # Show segmented image
        cv2.imshow("Segmented Image", segmented_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# Load the trained model
model_path = 'output/models/svm_model.pkl'
model = load_model(model_path)

# Create GUI
root = tk.Tk()
root.title("Image Classification")

Label(root, text="Unggah gambar untuk memprediksi penyakit daun padi:").pack(pady=10)
Button(root, text="Unggah gambar", command=lambda: upload_and_predict(model)).pack(pady=10)

result_label = Label(root, text="")
result_label.pack(pady=10)

root.mainloop()
