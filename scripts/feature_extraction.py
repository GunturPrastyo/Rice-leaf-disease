import cv2
import os
import numpy as np
import skimage.feature as skif
from skimage.feature import graycomatrix, graycoprops

def load_images_from_folder(folder):
    images = []
    valid_extensions = ('.jpg', '.jpeg', '.png')
    for filename in os.listdir(folder):
        if filename.lower().endswith(valid_extensions):
            img = cv2.imread(os.path.join(folder, filename))
            if img is not None:
                images.append((img, filename))
    return images

def extract_color_features(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Ambil nilai mean dan standar deviasi dari setiap channel HSV di seluruh gambar
    h_values = hsv_image[:, :, 0]
    s_values = hsv_image[:, :, 1]
    v_values = hsv_image[:, :, 2]

    # Ekstraksi mean dan standar deviasi untuk setiap channel HSV
    color_features = np.array([
        np.mean(h_values), np.std(h_values),
        np.mean(s_values), np.std(s_values),
        np.mean(v_values), np.std(v_values)
    ])
    return color_features


def extract_texture_features(image):
    # Mengubah gambar menjadi grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # sudut dan jarak
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]  
    distances = [1, 2, 3, 4, 5, 6] 
    
    # Menghitung GLCM untuk berbagai jarak dan sudut
    glcm = graycomatrix(gray_image, distances=distances, angles=angles, symmetric=True, normed=True)
    
    # Ekstraksi berbagai fitur tekstur
    contrast = graycoprops(glcm, 'contrast').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    energy = graycoprops(glcm, 'energy').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
    entropy = -np.sum(glcm * np.log(glcm + 1e-10))  
    
    texture_features = np.array([contrast, correlation, energy, homogeneity, dissimilarity, entropy])
    
    return texture_features

def extract_features(image):
    color_features = extract_color_features(image)  # Ekstraksi fitur warna dengan mask
    texture_features = extract_texture_features(image)
    features = np.hstack([color_features,   texture_features])  # Gabungkan semua fitur
    #features = np.hstack([color_features])
    #features = np.hstack([texture_features])
    return features

def process_folder(folder_path, label_map):
    features = []
    labels = []
    filenames = []
    for folder in label_map.keys():
        images = load_images_from_folder(os.path.join(folder_path, folder))
        for img, filename in images:
            features.append(extract_features(img))
            labels.append(label_map[folder])
            filenames.append(filename)
    return features, labels, filenames

def main():
    label_map = {'blast':0, 'blight': 1, 'tungro':2}
    train_features, train_labels, train_filenames = process_folder('output/segmentation/train', label_map)
    np.save('output/features/train_features.npy', train_features)
    np.save('output/features/train_labels.npy', train_labels)
    np.save('output/features/train_filenames.npy', train_filenames)
    test_features, test_labels, test_filenames = process_folder('output/segmentation/test', label_map)
    np.save('output/features/test_features.npy', test_features)
    np.save('output/features/test_labels.npy', test_labels)
    np.save('output/features/test_filenames.npy', test_filenames)

if __name__ == '__main__':
    main()
