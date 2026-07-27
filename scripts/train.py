import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os

def load_features_and_labels(data_type):
    features = np.load(f'output/features/{data_type}_features.npy')
    labels = np.load(f'output/features/{data_type}_labels.npy')
    filenames = np.load(f'output/features/{data_type}_filenames.npy')
    return features, labels, filenames

def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.show()

def main():
    os.makedirs('output/results', exist_ok=True)
    os.makedirs('output/models', exist_ok=True)

    # Load data train dan test
    X_train, y_train, train_filenames = load_features_and_labels('train')
    X_test, y_test, test_filenames = load_features_and_labels('test')

    # Inisialisasi dan latih model Multi-Class SVM
    model = svm.SVC(kernel='linear', decision_function_shape='ovr')
    model.fit(X_train, y_train)

    # Prediksi data test
    y_pred = model.predict(X_test)
    
    # Buat laporan klasifikasi
    target_names = ['blast', 'blight', 'tungro']  # Sesuaikan dengan semua kelas yang ada
     
    report = classification_report(y_test, y_pred, target_names=target_names)
    print(report)

    # Simpan laporan akurasi
    with open('output/results/accuracy_report.txt', 'w') as f:
        f.write(report)

    # Simpan model
    with open('output/models/svm_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    # Plot confusion matrix
    class_names = target_names
    plot_confusion_matrix(y_test, y_pred, class_names)

    # Identifikasi gambar yang salah klasifikasi
    misclassified_indices = np.where(y_test != y_pred)[0]
    if len(misclassified_indices) > 0:
        with open('output/results/misclassified_images.txt', 'w') as f:
            f.write("Misclassified Images:\n")
            for idx in misclassified_indices:
                actual_label = class_names[y_test[idx]]
                predicted_label = class_names[y_pred[idx]]
                f.write(f"Filename: {test_filenames[idx]}, Actual: {actual_label}, Predicted: {predicted_label}\n")
        print(f"Total misclassified images: {len(misclassified_indices)}")
    else:
        print("No misclassified images.")

if __name__ == '__main__':
    main()
