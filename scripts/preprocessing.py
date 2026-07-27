import cv2
import os
import numpy as np

def load_images_from_folder(folder):
    images = []
    valid_extensions = ('.jpg', '.jpeg', '.png')
    for filename in os.listdir(folder):
        if filename.lower().endswith(valid_extensions):
            img = cv2.imread(os.path.join(folder, filename))
            if img is not None:
                images.append((img, filename))
    return images

def preprocess_image(image):
    image = cv2.resize(image, (256, 256))  # Resize ke 256x256 piksel
    return image

def apply_hsv_segmentation(image):
    # Ubah ke ruang warna HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # rentang warna untuk daun
    lower_green = np.array([10, 40, 40])  # Batas bawah warna hijau 
    upper_green = np.array([80, 255, 255])  # Batas atas warna hijau 

    # Buat mask
    mask = cv2.inRange(hsv_image, lower_green, upper_green)

    # Terapkan mask pada gambar asli
    segmented_image = cv2.bitwise_and(image, image, mask=mask)

    return mask, segmented_image

def process_dataset(folders, output_root):
    for folder in folders:
        category_name = folder.split('/')[-1]
        output_path = f'output/segmentation/{output_root}/{category_name}'
        mask_path = f'output/segmentation/masks/{output_root}/{category_name}'
        hsv_path = f'output/segmentation/hsv/{output_root}/{category_name}' 
        os.makedirs(output_path, exist_ok=True)
        os.makedirs(mask_path, exist_ok=True)
        os.makedirs(hsv_path, exist_ok=True)  
        
        images = load_images_from_folder(folder)
        for idx, (img, filename) in enumerate(images):
            preprocessed_img = preprocess_image(img)  # Langkah 1: Preprocessing
            
            # Langkah 2: Segmentasi menggunakan HSV
            mask, segmented_img = apply_hsv_segmentation(preprocessed_img)

            # Simpan hasil mask, gambar tersegmentasi, dan HSV
            hsv_image = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2HSV)
            cv2.imwrite(f'{hsv_path}/{category_name}_hsv_{idx}.jpg', hsv_image)
            cv2.imwrite(f'{mask_path}/{category_name}_mask_{idx}.jpg', mask)
            cv2.imwrite(f'{output_path}/{category_name}_segmented_{idx}.jpg', segmented_img)


def main():
    dataset_path = 'input'
    train_folders = [
        f'{dataset_path}/train/blast',  
        f'{dataset_path}/train/blight',  
        f'{dataset_path}/train/tungro'
        ]
    
    test_folders = [
        f'{dataset_path}/test/blast',  
        f'{dataset_path}/test/blight',  
        f'{dataset_path}/test/tungro'
        ]

    # Proses dataset train
    process_dataset(train_folders, 'train')
        
    # Proses dataset test
    process_dataset(test_folders, 'test')

if __name__ == '__main__':
    main()
