import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, precision_score, recall_score, auc, roc_curve
from sklearn.preprocessing import label_binarize
from data_preprocess import X, y, le, DATASET_DIR



SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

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
        random.shuffle(idxs)
        train_idx.extend(idxs[:n_per_class])
        test_idx.extend(idxs[n_per_class:])
    X_train = X[train_idx]
    y_train = y_labels[train_idx]
    X_test = X[test_idx]
    y_test = y_labels[test_idx]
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

class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def train_and_eval_cnn():

    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    result_dir = 'cnn_result_with_label'
    multi_class_dir = 'Multi-class Weather Dataset'
    X_train, X_test, y_train, y_test, img_paths_train, img_paths_test = sample_balanced_train_test(X, y, le, multi_class_dir, n_per_class=100)
    print(f"The sample size of the training set: {len(X_train)}, The number of test set samples: {len(X_test)}")
    import shutil
    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    result_dir = 'cnn_result_with_label'
    for c in fine_classes:
        folder = os.path.join(result_dir, c)
        if os.path.exists(folder):
            try:
                shutil.rmtree(folder)
            except Exception as e:
                print(f"Failed to clear the folder: {folder}, {e}")
        os.makedirs(folder, exist_ok=True)

    vis_dir = 'visualization_results'
    os.makedirs(vis_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(le.classes_)
    X_tensor = torch.tensor(X_train / 255.0, dtype=torch.float32).permute(0, 3, 1, 2)
    y_tensor = torch.tensor(le.transform(y_train), dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    model = SimpleCNN(num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    for epoch in range(10):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
    model.eval()
    X_test_tensor = torch.tensor(X_test / 255.0, dtype=torch.float32).permute(0, 3, 1, 2)
    with torch.no_grad():
        logits = model(X_test_tensor.to(device))
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
    big_to_fine = {
        'Cloudy': ['Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast'],
        'Rain': ['Rain_Moderate', 'Rain_Normal', 'Rain_Heavy'],
        'Shine': ['Shine_PartlyCloudy', 'Shine_Clear'],
        'Sunrise': ['Sunrise_Landscape', 'Sunrise_Aerial']
    }
    all_preds = []
    all_probs = []
    for i, img_name in enumerate(img_paths_test):
        img_big = None
        for big in big_to_fine:
            if img_name.startswith(big + os.sep) or img_name.startswith(big + '/'):  # 只看一级目录
                img_big = big
                break
        if img_big:
            valid_labels = big_to_fine[img_big]
            valid_idx = [np.where(le.classes_ == v)[0][0] for v in valid_labels]
            sub_probs = probs[i][valid_idx]
            pred_sub = valid_idx[np.argmax(sub_probs)]
            label = le.inverse_transform([pred_sub])[0]
            print(f"Image: {img_name}  Predict weather categories: {label}")
            if 'output_img_set' not in locals():
                output_img_set = set()
            output_img_set.add(f"{label}/{os.path.basename(img_name)}")
            img_path_full = os.path.join(multi_class_dir, img_name)
            try:
                img_cv = cv2.imread(img_path_full)
                if img_cv is not None:
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    cv2.putText(img_cv, f"{label}", (10, 30), font, 1, (0, 0, 255), 2, cv2.LINE_AA)
                    label_main = label.split('_')[0]
                    img_main = img_name.split(os.sep)[0] if os.sep in img_name else img_name.split('/')[0]
                    if label_main == img_main:
                        save_dir = os.path.join(result_dir, label)
                        os.makedirs(save_dir, exist_ok=True)
                        save_path = os.path.join(save_dir, os.path.basename(img_name))
                        cv2.imwrite(save_path, img_cv)
                    else:
                        print(f"If the main classes are inconsistent, skip and save directly:{img_name} predicted {label}")
            except Exception as e:
                print(f"Unable to process the picture {img_path_full}: {e}")
            all_preds.append(pred_sub)
            all_probs.append(probs[i])
    y_pred = np.array(all_preds)
    y_true = le.transform(y_test)
    pred_labels = le.inverse_transform(y_pred)
    print("\nCNN Evaluation result:")
    print("Accuracy: {:.4f}".format(accuracy_score(y_true, y_pred)))
    print("F1 score : {:.4f}".format(f1_score(y_true, y_pred, average='macro')))
    print("Precision : {:.4f}".format(precision_score(y_true, y_pred, average='macro', zero_division=1)))
    print("Recall : {:.4f}".format(recall_score(y_true, y_pred, average='macro', zero_division=1)))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    try:
        if len(np.unique(y_true)) > 1:
            print("AUC-ROC: {:.4f}".format(roc_auc_score(y_true, np.array(all_probs), multi_class='ovr')))
    except Exception as e:
        print("AUC-ROC calculated failed:", e)
    vis_dir = 'visualization_results'
    fine_classes = [
        'Cloudy_AboutToRain', 'Cloudy_Multicloud', 'Cloudy_Overcast',
        'Rain_Heavy', 'Rain_Moderate', 'Rain_Normal',
        'Shine_Clear', 'Shine_PartlyCloudy',
        'Sunrise_Aerial', 'Sunrise_Landscape'
    ]
    result_dir = 'cnn_result_with_label'
    for c in fine_classes:
        folder = os.path.join(result_dir, c)
        if os.path.exists(folder):
            for f in os.listdir(folder):
                fp = os.path.join(folder, f)
                key = f"{c}/{f}"
                if os.path.isfile(fp) and key not in output_img_set:
                    try:
                        os.remove(fp)
                    except Exception as e:
                        print(f"Failed to clear more than one image: {fp}, {e}")
    os.makedirs(vis_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('CNN Confusion Matrix')
    plt.tight_layout()
    cm_path = os.path.join(vis_dir, f"cnn_confusion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plt.savefig(cm_path)
    plt.close()
    try:
        y_true_bin = label_binarize(y_true, classes=range(len(le.classes_)))
        all_probs_arr = np.array(all_probs)
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        plt.figure(figsize=(7,6))
        for i in range(len(le.classes_)):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], all_probs_arr[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            plt.plot(fpr[i], tpr[i], label=f"{le.classes_[i]} (AUC={roc_auc[i]:.3f})")
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('CNN ROC Curve')
        plt.legend()
        roc_path = os.path.join(vis_dir, f"cnn_roc_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.savefig(roc_path)
        plt.close()
    except Exception as e:
        pass
    for c in fine_classes:
        os.makedirs(os.path.join(result_dir, c), exist_ok=True)
if __name__ == "__main__":
    from collections import Counter
    all_counts = Counter(le.inverse_transform(le.transform(y)))
    for k, v in all_counts.items():
        pass
    train_and_eval_cnn()


