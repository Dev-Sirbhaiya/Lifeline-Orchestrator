"""
Image‑based CTG classifier.

This agent converts tabular CTG features into realistic fetal heart rate strips
and uterine contraction tracings and then trains a convolutional neural network
to classify them. Two modes are supported via the ``mode`` parameter: the
default "standard" mode uses a modest number of epochs, while "high" mode
trains longer for potentially better performance.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

TARGET = 'NSP'

# ---- NEW: safe segment adder to avoid broadcasting errors ----
def _safe_add_segment(arr: np.ndarray, start: int, shape: np.ndarray, scale: float = 1.0):
    """Add ``shape`` into 1D array ``arr`` starting at ``start``, clipping to bounds."""
    n = arr.shape[-1]
    if start >= n:
        return
    start = max(0, int(start))
    end = min(n, start + int(len(shape)))
    seg_len = end - start
    if seg_len <= 0:
        return
    arr[start:end] += scale * shape[:seg_len]


def generate_realistic_ctg_strip(row, W=256, H=128):
    """Generate a realistic CTG strip image for a single record."""
    t = np.linspace(0, 10, W)
    baseline = row['LB']
    stv_component = row['ASTV'] * np.random.randn(W) * 0.3
    ltv_component = row['ALTV'] * np.sin(2 * np.pi * 0.05 * t + np.random.rand() * 2 * np.pi)
    fhr = baseline + stv_component + ltv_component

    # Accelerations
    if row['AC'] > 0:
        n_accel = min(int(row['AC']), 5)
        for _ in range(n_accel):
            accel_start = np.random.randint(10, W - 30)
            accel_duration = np.random.randint(15, 30)
            accel_amplitude = 15 + np.random.randn() * 3
            accel_shape = np.exp(-((np.arange(accel_duration) - accel_duration / 2) ** 2) / (2 * (accel_duration / 4) ** 2))
            _safe_add_segment(fhr, accel_start, accel_shape, accel_amplitude)

    # Early decelerations
    if row['DL'] > 0:
        n_early = min(int(row['DL'] * 0.5), 3)
        for _ in range(n_early):
            decel_start = np.random.randint(10, W - 40)
            decel_duration = np.random.randint(30, 50)
            decel_amplitude = 15 + np.random.randn() * 5
            decel_shape = np.exp(-((np.arange(decel_duration) - decel_duration / 2) ** 2) / (2 * (decel_duration / 3) ** 2))
            _safe_add_segment(fhr, decel_start, decel_shape, -decel_amplitude)

    # Late decelerations
    if row['DS'] > 0 or row['DP'] > 0:
        n_late = min(int(row['DS'] * 0.3 + row['DP'] * 0.5), 4)
        for _ in range(n_late):
            decel_start = np.random.randint(10, W - 40)
            decel_duration = np.random.randint(40, 60)
            decel_amplitude = 20 + np.random.randn() * 7
            rise_time = int(decel_duration * 0.3)
            fall_time = decel_duration - rise_time
            rise = np.linspace(0, 1, rise_time)
            fall = np.exp(-np.linspace(0, 3, fall_time))
            decel_shape = np.concatenate([rise, fall])
            if decel_shape.max() > 0:
                decel_shape = decel_shape / decel_shape.max()
            _safe_add_segment(fhr, decel_start, decel_shape, -decel_amplitude)

    # Variable decelerations
    if row['DR'] > 0:
        n_var = min(int(row['DR']), 2)
        for _ in range(n_var):
            decel_start = np.random.randint(10, W - 30)
            decel_duration = np.random.randint(15, 40)
            decel_amplitude = 25 + np.random.randn() * 10
            decel_shape = 1 - np.abs(np.linspace(-1, 1, decel_duration))
            _safe_add_segment(fhr, decel_start, decel_shape, -decel_amplitude)

    # Uterine contractions
    uc = np.zeros(W)
    n_contractions = max(1, int(row['UC']))
    for _ in range(n_contractions):
        cont_start = np.random.randint(0, W - 60)
        cont_duration = np.random.randint(40, 80)
        cont_amplitude = 50 + np.random.randn() * 20
        cont_shape = np.exp(-((np.arange(cont_duration) - cont_duration / 2) ** 2) / (2 * (cont_duration / 4) ** 2))
        _safe_add_segment(uc, cont_start, cont_shape, cont_amplitude)
    uc += 10 + np.random.randn(W) * 2

    # Normalize FHR and UC
    fhr = np.clip(fhr, 50, 200)
    fhr_norm = (fhr - 110) / 40
    uc_norm = uc / 100

    # Build three‑channel image
    decel_zones = np.zeros(W)
    for i in range(1, W - 1):
        if fhr[i] < fhr[i - 1] - 5 and fhr[i] < fhr[i + 1] - 5:
            left = max(0, i - 10)
            right = min(W, i + 10)
            decel_zones[left:right] = 1

    img = np.zeros((3, H, W), dtype=np.float32)
    for h in range(H):
        col = h * W // H
        y_fhr = int((1 - fhr_norm[col]) * H * 0.4 + H * 0.1)
        y_uc = int((1 - uc_norm[col]) * H * 0.3 + H * 0.6)
        if 0 <= y_fhr < H:
            img[0, max(0, y_fhr - 1):min(H, y_fhr + 2), col] = 1
        if 0 <= y_uc < H:
            img[1, max(0, y_uc - 1):min(H, y_uc + 2), col] = 1
        img[2, :, col] = decel_zones[col]

    # Smooth channels
    from scipy.ndimage import gaussian_filter
    for c in range(3):
        img[c] = gaussian_filter(img[c], sigma=0.5)
    return img


class ImprovedCTGNet(nn.Module):
    """Enhanced CNN with simple attention for CTG strip classification."""
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.attention = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=1),
            nn.Sigmoid(),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.bn3(self.conv3(x)))
        att = self.attention(x)
        x = x * att
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class StripVisionAgent:
    """Vision agent converting CTG records into strips and training a CNN classifier.

    Parameters
    ----------
    epochs : int, default 15
        Number of epochs to train in standard mode. This value may be increased
        automatically in high mode.
    mode : {"standard", "high"}, default "standard"
        Training mode controlling the number of epochs. In high mode the agent
        trains for more epochs to achieve better performance at the cost of
        runtime.
    """

    def __init__(self, epochs: int = 15, mode: str = "standard"):
        self.mode = (mode or "standard").lower()
        # Use provided epochs but ensure longer training in high mode
        self.epochs = epochs
        if self.mode == "high":
            # At least double the epochs in high mode
            self.epochs = max(self.epochs * 2, self.epochs + 10)
        self.model = ImprovedCTGNet()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train(self, df):
        # Generate realistic CTG strips
        X = np.stack([generate_realistic_ctg_strip(row) for _, row in df.iterrows()])
        y = df[TARGET].values

        # Augment pathological cases
        X_aug, y_aug = [], []
        for i in range(len(X)):
            X_aug.append(X[i])
            y_aug.append(y[i])
            if y[i] == 2:
                for _ in range(2):
                    aug_img = X[i].copy()
                    aug_img += np.random.randn(*aug_img.shape) * 0.05
                    shift = np.random.randint(-5, 5)
                    aug_img = np.roll(aug_img, shift, axis=2)
                    X_aug.append(aug_img)
                    y_aug.append(y[i])
        X = np.array(X_aug)
        y = np.array(y_aug)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        X_train = torch.tensor(X_train)
        y_train = torch.tensor(y_train, dtype=torch.long)
        X_test = torch.tensor(X_test)
        y_test = torch.tensor(y_test, dtype=torch.long)

        # Training with class weights
        class_weights = torch.tensor([1.0, 2.0, 3.0]).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        self.model.train()
        for _ in range(self.epochs):
            idx = torch.randperm(len(X_train))
            for i in range(0, len(X_train), 16):
                b = idx[i:i + 16]
                bx = X_train[b].to(self.device)
                by = y_train[b].to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(bx), by)
                loss.backward()
                optimizer.step()
            scheduler.step()

        # Evaluation
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X_test.to(self.device)).argmax(1).cpu().numpy()

        from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
        return {
            "balanced_accuracy": float(balanced_accuracy_score(y_test.numpy(), preds)),
            "macro_f1": float(f1_score(y_test.numpy(), preds, average='macro')),
            "pathologic_recall": float(recall_score(y_test.numpy(), preds, labels=[2], average='macro')) if 2 in set(y_test.numpy()) else None,
        }

    def predict_proba(self, df):
        X = np.stack([generate_realistic_ctg_strip(row) for _, row in df.iterrows()])
        X = torch.tensor(X).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X).cpu().numpy()
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)