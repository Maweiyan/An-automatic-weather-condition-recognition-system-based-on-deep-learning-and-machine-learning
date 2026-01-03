import os
import random
import numpy as np
import xgboost as xgb
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, precision_score, recall_score, auc, roc_curve
from sklearn.preprocessing import label_binarize
from data_preprocess import X, y, le, DATASET_DIR

def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

def sample_balanced_train_test(X, y, le, base_dir, n_per_class=100):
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
        idxs = sorted(idxs)
        random.shuffle(idxs)
        train_idx.extend(idxs[:n_per_class])
        test_idx.extend(idxs[n_per_class:])
    X_train = X_flat[train_idx]
    y_train = y_labels[train_idx]
    X_test = X_flat[test_idx]
    y_test = y_labels[test_idx]
    img_paths_all = []
    classes = os.listdir('Multi-class Weather Dataset')
    for label_dir in classes:
        class_dir = os.path.join('Multi-class Weather Dataset', label_dir)
        if not os.path.isdir(class_dir):
            continue
        for img_name in os.listdir(class_dir):
            img_paths_all.append(os.path.join(label_dir, img_name))
    img_paths_train = [img_paths_all[i] for i in train_idx]
    img_paths_test = [img_paths_all[i] for i in test_idx]
    return X_train, X_test, y_train, y_test, img_paths_train, img_paths_test

def predict_all_images():
    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    result_dir = 'xgb_result_with_label'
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
    dtrain = xgb.DMatrix(X_flat, label=y_encoded)
    params = {
        'objective': 'multi:softprob',
        'num_class': num_classes,
        'eval_metric': 'mlogloss',
        'verbosity': 0
    }
    bst = xgb.train(params, dtrain, num_boost_round=100, verbose_eval=False)
    y_proba = bst.predict(dtrain)
    print("y_proba shape:", y_proba.shape)
    if y_proba.ndim == 1:
        raise RuntimeError("y_proba is still one-dimensional, indicating that the model has not correctly output the probability distribution. Please ensure that objective='multi:softprob' Resaved and run the code。The current shape: {}".format(y_proba.shape))
    fine_class_groups = {
        'Cloudy': ['Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast'],
        'Rain': ['Rain_Heavy', 'Rain_Moderate', 'Rain_Normal'],
        'Shine': ['Shine_Clear', 'Shine_PartlyCloudy'],
        'Sunrise': ['Sunrise_Aerial', 'Sunrise_Landscape']
    }
    img_paths = []
    classes = os.listdir('Multi-class Weather Dataset')
    for label_dir in classes:
        class_dir = os.path.join('Multi-class Weather Dataset', label_dir)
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
        sub_probs = y_proba[idx][valid_idx]
        pred_sub = valid_idx[np.argmax(sub_probs)]
        all_preds.append(pred_sub)
    y_pred = np.array(all_preds)
    pred_labels = le.inverse_transform(y_pred)
    result_dir = 'xgb_result_with_label'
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
    total = len(pred_labels)
    y_true = le.transform(y)
    print("Start outputting the prediction results for each image：")
    for idx, label in enumerate(pred_labels):
        img_name = img_paths[idx] if idx < len(img_paths) else f"图片{idx+1}.jpg"
        print(f"Image: {img_name}  Predicted weather categories: {label}")
        if label == le.inverse_transform([y_true[idx]])[0]:
            correct += 1
            img_path_full = os.path.join('Multi-class Weather Dataset', img_name)
            try:
                img_cv = cv2.imread(img_path_full)
                if img_cv is not None:
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    cv2.putText(img_cv, f"{label}", (10, 30), font, 1, (0, 0, 255), 2, cv2.LINE_AA)
                    img_big = None
                    if img_name.startswith('Cloudy'):
                        img_big = 'Cloudy'
                    elif img_name.startswith('Rain'):
                        img_big = 'Rain'
                    elif img_name.startswith('Shine'):
                        img_big = 'Shine'
                    elif img_name.startswith('Sunrise'):
                        img_big = 'Sunrise'
                    if img_big:
                        save_dir = os.path.join('xgb_result_with_label', img_big, label)
                    else:
                        save_dir = os.path.join('xgb_result_with_label', label)
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, os.path.basename(img_name))
                    cv2.imwrite(save_path, img_cv)
                else:
                    print(f"Cannot read the image {img_path_full}")
            except Exception as e:
                print(f"Unable to process the image {img_path_full}: {e}")
    acc = correct / total if total > 0 else 0
    print(f"XGBoost Image categories: {acc:.4f}")

def train_xgboost(X_train, y_train, X_test, y_test, num_classes):
    print("The data loading is complete. The total number of samples:", len(X_train) + len(X_test))
    vis_dir = 'visualization_results'
    os.makedirs(vis_dir, exist_ok=True)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    params = {
        'objective': 'multi:softprob',
        'num_class': num_classes,
        'eval_metric': 'mlogloss',
        'verbosity': 0,
        'seed': 42
    }
    bst = xgb.train(params, dtrain, num_boost_round=100)
    y_proba = bst.predict(dtest)
    y_pred = np.argmax(y_proba, axis=1)

    print("\nXGBoost Evaluation:")
    print("Accuracy: {:.4f}".format(accuracy_score(y_test, y_pred)))
    print("F1 score: {:.4f}".format(f1_score(y_test, y_pred, average='macro', zero_division=0)))
    print("Precision: {:.4f}".format(precision_score(y_test, y_pred, average='macro', zero_division=0)))
    print("Recall: {:.4f}".format(recall_score(y_test, y_pred, average='macro', zero_division=0)))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    try:
        if y_proba.ndim == 2 and y_proba.shape[1] > 1:
            print("AUC-ROC: {:.4f}".format(roc_auc_score(y_test, y_proba, multi_class='ovr')))
    except Exception as e:
        print("AUC-ROC calculated failed:", e)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('XGBoost Confusion Matrix')
    cm_path = os.path.join(vis_dir, f"xgb_confusion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plt.savefig(cm_path)
    plt.close()
    try:
        y_true_bin = label_binarize(y_test, classes=range(num_classes))
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        plt.figure(figsize=(7,6))
        for i in range(num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            plt.plot(fpr[i], tpr[i], label=f"{le.classes_[i]} (AUC={roc_auc[i]:.3f})")
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('XGBoost ROC Curve ')
        plt.legend()
        roc_path = os.path.join(vis_dir, f"xgb_roc_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.savefig(roc_path)
        plt.close()
    except Exception as e:
        print(" The XGBoost ROC curve drawing failed:", e)
    result_dir = 'xgb_result_with_label'
    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    for fine in fine_classes:
        folder = os.path.join(result_dir, fine)
        if os.path.exists(folder):
            for f in os.listdir(folder):
                fp = os.path.join(folder, f)
                if os.path.isfile(fp):
                    os.remove(fp)
    os.makedirs(result_dir, exist_ok=True)
    big_to_fine = {
        'Cloudy': ['Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast'],
        'Rain': ['Rain_Heavy', 'Rain_Moderate', 'Rain_Normal'],
        'Shine': ['Shine_Clear', 'Shine_PartlyCloudy'],
        'Sunrise': ['Sunrise_Aerial', 'Sunrise_Landscape']
    }
    for idx, label_idx in enumerate(y_pred):
        label = le.inverse_transform([label_idx])[0]
        img_name = img_paths_test[idx] if idx < len(img_paths_test) else f"Image{idx+1}.jpg"
        print(f"Image: {img_name} Predicted weather categories: {label}")
        img_path_full = os.path.join('Multi-class Weather Dataset', img_name)
        try:
            img_cv = cv2.imread(img_path_full)
            if img_cv is not None:
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(img_cv, f"{label}", (10, 30), font, 1, (0, 0, 255), 2, cv2.LINE_AA)
                img_big = None
                for big in big_to_fine:
                    if img_name.startswith(big + os.sep) or img_name.startswith(big + '/'):
                        img_big = big
                        break
                if img_big and label in big_to_fine[img_big]:
                    save_dir = os.path.join(result_dir, label)
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, os.path.basename(img_name))
                    cv2.imwrite(save_path, img_cv)
                    print(f"Image: {img_name} saved")
                else:
                    print(f"Image: {img_name} predicted as {label}, but not saved due to class mismatch.")
            else:
                print(f"Cannot read the image {img_path_full}")
        except Exception as e:
            print(f"Unable to process the image {img_path_full}: {e}")

if __name__ == "__main__":
    set_global_seed(42)
    X_train, X_test, y_train, y_test, img_paths_train, img_paths_test = sample_balanced_train_test(X, y, le, 'Multi-class Weather Dataset', n_per_class=100)
    print(f"Training set sample: {len(X_train)}，Test set sample: {len(X_test)}")
    num_classes = len(le.classes_)
    train_xgboost(X_train, le.transform(y_train), X_test, le.transform(y_test), num_classes)
