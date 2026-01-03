import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torchvision import transforms


DATASET_DIR = 'Multi-class Weather Dataset'
IMG_SIZE = (64, 64)

transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
])

def load_images_and_labels(dataset_dir):
    images = []
    labels = []
    for label in ['Cloudy', 'Rain', 'Shine', 'Sunrise']:
        class_dir = os.path.join(dataset_dir, label)
        if not os.path.isdir(class_dir):
            continue
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            try:
                img = Image.open(img_path).convert('RGB')
                img = img.resize(IMG_SIZE)
                img_np = np.array(img)
                gray = np.mean(img_np, axis=2)
                avg_brightness = np.mean(gray)
                contrast = np.std(gray)
                h = img_np.shape[0]
                w = img_np.shape[1]
                upper_part = img_np[:int(h*0.4), :, :]
                upper_brightness = np.mean(upper_part)
                if label == 'Sunrise':
                    if upper_brightness > 170 and avg_brightness <= 140:
                        fine_label = 'Sunrise_Aerial'
                    else:
                        fine_label = 'Sunrise_Landscape'
                elif label == 'Shine':
                    if avg_brightness > 180 and contrast < 60:
                        fine_label = 'Shine_Clear'
                    else:
                        fine_label = 'Shine_PartlyCloudy'
                elif label == 'Rain' and 'rain' in img_name.lower():
                    if avg_brightness < 90 and contrast > 50:
                        fine_label = 'Rain_Heavy'
                    elif avg_brightness < 120 and 35 < contrast <= 55:
                        fine_label = 'Rain_Moderate'
                    else:
                        fine_label = 'Rain_Normal'
                elif label == 'Cloudy':
                    if 120 < upper_brightness < 170 and contrast > 35 and avg_brightness > 120:
                        fine_label = 'Cloudy_Multicloud'
                    elif avg_brightness <= 120 and contrast > 35:
                        fine_label = 'Cloudy_Overcast'
                    elif avg_brightness <= 120 and contrast <= 35:
                        fine_label = 'Cloudy_AboutToRain'
                    else:
                        fine_label = 'Cloudy_Multicloud'
                else:
                    continue
                labels.append(fine_label)
                images.append(img_np)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    return np.array(images), np.array(labels)

X, y = load_images_and_labels(DATASET_DIR)

le = LabelEncoder()
y_encoded = le.fit_transform(y)
import pickle
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print(f"The data loading is complete. The total number of samples: {len(X)}")
