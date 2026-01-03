import os
import random
import numpy as np
import lightgbm as lgb
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, precision_score, recall_score, auc, roc_curve
from sklearn.preprocessing import label_binarize
from data_preprocess import X, y, le, DATASET_DIR


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

def predict_all_images():
    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    result_dir = 'lightgbm_result_with_label'
    for c in fine_classes:
        folder = os.path.join(result_dir, c)
        if os.path.exists(folder):
            for f in os.listdir(folder):
                fp = os.path.join(folder, f)
                if os.path.isfile(fp):
                    os.remove(fp)

    X_flat = X.reshape(X.shape[0], -1)
    num_classes = len(le.classes_)
    y_encoded = le.transform(y)
    lgb_train = lgb.Dataset(X_flat, y_encoded)

    params = {
        'objective': 'multiclass',
        'num_class': num_classes,
        'metric': 'multi_logloss',
        'verbosity': -1
    }
    gbm = lgb.train(params, lgb_train, num_boost_round=100)
    y_proba = gbm.predict(X_flat)  # shape: (n_samples, n_classes)
    # fine-grained class groups
    fine_class_groups = {
        'Cloudy': ['Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast'],
        'Rain': ['Rain_Heavy', 'Rain_Moderate', 'Rain_Normal'],
        'Shine': ['Shine_Clear', 'Shine_PartlyCloudy'],
        'Sunrise': ['Sunrise_Aerial', 'Sunrise_Landscape']
    }
    img_paths = []
    classes = os.listdir(DATASET_DIR)
    for label_dir in classes:
        class_dir = os.path.join(DATASET_DIR, label_dir)
        if not os.path.isdir(class_dir):
            continue
        for img_name in os.listdir(class_dir):
            img_paths.append(os.path.join(label_dir, img_name))
    all_preds = []
    for idx in range(y_proba.shape[0]):
        if idx < len(img_paths):
            img_path = img_paths[idx]
            if img_path.startswith('Cloudy'):
                valid_labels = fine_class_groups['Cloudy']
            elif img_path.startswith('Rain'):
                valid_labels = fine_class_groups['Rain']
            elif img_path.startswith('Shine'):
                valid_labels = fine_class_groups['Shine']
            elif img_path.startswith('Sunrise'):
                valid_labels = fine_class_groups['Sunrise']
            else:
                valid_labels = list(le.classes_)
        else:
            valid_labels = list(le.classes_)
        valid_idx = [np.where(le.classes_ == v)[0][0] for v in valid_labels]
        # choose the max probability among these indices
        sub_probs = y_proba[idx][valid_idx]
        pred_sub = valid_idx[np.argmax(sub_probs)]
        all_preds.append(pred_sub)
    y_pred = np.array(all_preds)
    pred_labels = le.inverse_transform(y_pred)
    y_true = y_encoded

    img_paths = []
    classes = os.listdir(DATASET_DIR)
    for label in classes:
        class_dir = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(class_dir):
            continue
        for img_name in os.listdir(class_dir):
            img_paths.append(os.path.join(label, img_name))

    result_dir = 'lightgbm_result_with_label'
    os.makedirs(result_dir, exist_ok=True)
    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    for c in fine_classes:
        os.makedirs(os.path.join(result_dir, c), exist_ok=True)

    correct = 0
    y_true = le.transform(y)
    print("Start outputting the prediction results for each image:")
    for idx, label in enumerate(pred_labels):
        img_name = img_paths[idx] if idx < len(img_paths) else f"Image{idx+1}.jpg"
        print(f"Image: {img_name}  Predicted weather categories: {label}")
        if label == le.inverse_transform([y_true[idx]])[0]:
            correct += 1
        img_path_full = os.path.join(DATASET_DIR, img_name)
        try:
            img_cv = cv2.imread(img_path_full)
            if img_cv is not None:
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(img_cv, f"{label}", (10, 30), font, 1, (0, 0, 255), 2, cv2.LINE_AA)
                # save to corresponding class subfolder
                save_dir = os.path.join(result_dir, label)
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, os.path.basename(img_name))
                cv2.imwrite(save_path, img_cv)
            else:
                print(f"No read image {img_path_full}")
        except Exception as e:
            print(f"No process image {img_path_full}: {e}")
    total = len(pred_labels)
    acc = correct / total if total > 0 else 0
    print(f"LightGBM image categories: {acc:.4f}")
    print("All images have been output.")
    cloudy_dir = os.path.join(DATASET_DIR, 'Cloudy')
    cloudy_result_dir = os.path.join(result_dir, 'Cloudy')
    os.makedirs(cloudy_result_dir, exist_ok=True)
    if os.path.exists(cloudy_dir):
        for img_name in os.listdir(cloudy_dir):
            img_path = os.path.join(cloudy_dir, img_name)
            img_idx = None
            for idx, p in enumerate(img_paths):
                if p == os.path.join('Cloudy', img_name):
                    img_idx = idx
                    break
            if img_idx is not None:
                label = pred_labels[img_idx]
                img_cv = cv2.imread(img_path)
                if img_cv is not None:
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    cv2.putText(img_cv, f"{label}", (10, 30), font, 1, (0, 0, 255), 2, cv2.LINE_AA)
                    save_path = os.path.join(cloudy_result_dir, img_name)
                    cv2.imwrite(save_path, img_cv)

def sample_balanced_train_test(X, y, le, base_dir, n_per_class=100):
    X_flat = X.reshape(X.shape[0], -1)
    y_labels = np.array(y)
    X_flat = X.reshape(X.shape[0], -1)
    y_labels = np.array(y)
    big_classes = ['Cloudy', 'Rain', 'Shine', 'Sunrise']
    idx_by_big = {bc: [] for bc in big_classes}
    for idx, label in enumerate(y_labels):
        for bc in big_classes:
            if label.startswith(bc):
                idx_by_big[bc].append(idx)
                break
    train_idx, test_idx = [], []
    for bc in big_classes:
        idxs = idx_by_big[bc]
        idxs.sort(key=lambda i: str(i))
        random.Random(SEED).shuffle(idxs)
        train_idx.extend(idxs[:n_per_class])
        test_idx.extend(idxs[n_per_class:])
    X_train = X_flat[train_idx]
    y_train = y_labels[train_idx]
    X_test = X_flat[test_idx]
    y_test = y_labels[test_idx]
    # train/test image paths
    img_paths_all = []
    classes = os.listdir(base_dir)
    for label_dir in classes:
        class_dir = os.path.join(base_dir, label_dir)
        if not os.path.isdir(class_dir):
            continue
        for img_name in os.listdir(class_dir):
            img_paths_all.append(os.path.join(label_dir, img_name))
    img_paths_train = [img_paths_all[i] for i in train_idx]
    img_paths_test = [img_paths_all[i] for i in test_idx]
    return X_train, X_test, y_train, y_test, img_paths_train, img_paths_test

if __name__ == "__main__":
    print(f"The data loading is complete. The total number of samples: {len(X)}")
    # Sample balanced train/test split
    X_train, X_test, y_train, y_test, img_paths_train, img_paths_test = sample_balanced_train_test(X, y, le, DATASET_DIR, n_per_class=100)
    print(f"The sample size of the training set: {len(X_train)}, The number of test set samples: {len(X_test)}")

    y_train_enc = le.transform(y_train)
    y_test_enc = le.transform(y_test)
    num_classes = len(le.classes_)

    lgb_train = lgb.Dataset(X_train, y_train_enc)
    lgb_test = lgb.Dataset(X_test, y_test_enc, reference=lgb_train)
    params = {
        'objective': 'multiclass',
        'num_class': num_classes,
        'metric': 'multi_logloss',
        'verbosity': -1
    }
    gbm = lgb.train(params, lgb_train, num_boost_round=100)

    y_pred_proba = gbm.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_pred_labels = le.inverse_transform(y_pred)
    acc = accuracy_score(y_test_enc, y_pred)
    f1 = f1_score(y_test_enc, y_pred, average='weighted')
    precision = precision_score(y_test_enc, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test_enc, y_pred, average='weighted', zero_division=0)
    print("\nLightGBM Evaluation result:")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 score: {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test_enc, y_pred))

    try:
        y_test_bin = label_binarize(y_test_enc, classes=range(num_classes))
        auc_score = roc_auc_score(y_test_bin, y_pred_proba, average='macro', multi_class='ovr')
        print(f"AUC : {auc_score:.4f}")
    except Exception as e:
        print(f"AUC calculation failed: {e}")

    print("Image predictions:")
    result_dir = 'lightgbm_result_with_label'
    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    for c in fine_classes:
        folder = os.path.join(result_dir, c)
        if os.path.exists(folder):
            for f in os.listdir(folder):
                fp = os.path.join(folder, f)
                if os.path.isfile(fp):
                    os.remove(fp)
    fine_class_groups = {
        'Cloudy': ['Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast'],
        'Rain': ['Rain_Heavy', 'Rain_Moderate', 'Rain_Normal'],
        'Shine': ['Shine_Clear', 'Shine_PartlyCloudy'],
        'Sunrise': ['Sunrise_Aerial', 'Sunrise_Landscape']
    }
    for img_name, label in zip(img_paths_test, y_pred_labels):
        major_class = None
        if img_name.startswith('Cloudy'):
            major_class = 'Cloudy'
        elif img_name.startswith('Rain'):
            major_class = 'Rain'
        elif img_name.startswith('Shine'):
            major_class = 'Shine'
        elif img_name.startswith('Sunrise'):
            major_class = 'Sunrise'
        if major_class and label in fine_class_groups[major_class]:
            print(f"Image: {img_name}  Predict weather categories: {label}")
            src_path = os.path.join(DATASET_DIR, img_name)
            save_dir = os.path.join(result_dir, label)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, os.path.basename(img_name))
            try:
                img_cv = cv2.imread(src_path)
                if img_cv is not None:
                    cv2.imwrite(save_path, img_cv)
                else:
                    print(f"Warning: Could not read image {src_path}")
            except Exception as e:
                print(f"Error saving image {src_path} to {save_path}: {e}")



