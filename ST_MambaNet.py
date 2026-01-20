import random
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, cohen_kappa_score
import numpy as np
from dataload import load_bciciv2b_data_single_subject, load_selfVR_single_subject, load_selfImage_single_subject, load_selfVedio_single_subject

# 固定随机种子
def set_seed(seed=2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
set_seed(20020373)

# ==================== Mamba Block（Conv + SSM + Gate） ====================
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, top_L=256):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.top_L = top_L

        # Conv 分支（逐通道 depthwise）
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=d_conv,
                              groups=d_model, padding=d_conv // 2, bias=True)
        self.norm = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()

        # SSM 参数
        A_init = torch.arange(1, d_state + 1).repeat(d_model, 1).float()
        self.A_log = nn.Parameter(torch.log(A_init))  # 负指数（稳定）
        self.D = nn.Parameter(torch.ones(d_model))    # 残差系数
        self.register_buffer('time_idx', torch.arange(top_L).float().unsqueeze(0))

        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Gate 分支
        self.gate_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: [B, T, C=d_model]
        B, T, C = x.shape

        # 1) Conv 分支
        x_conv = x.transpose(1, 2)                 # [B, C, T]
        x_conv = self.conv(x_conv)
        x_conv = self.norm(x_conv)
        x_conv = self.act(x_conv).transpose(1, 2)  # [B, T_conv, C]

        # 2) Gate 分支（使用输入 x 做门控）
        gate = torch.sigmoid(self.gate_proj(x))    # [B, T_gate, C]

        # 3) SSM
        x_ssm = self._ssm_truncated(x_conv)        # [B, T_ssm, C]

        # —— 对齐时间长度（防 off-by-one）——
        min_len = min(x_ssm.size(1), gate.size(1))
        if x_ssm.size(1) != gate.size(1):
            x_ssm = x_ssm[:, :min_len, :]
            gate  = gate[:,  :min_len, :]

        # 4) 融合
        y = x_ssm * gate

        # 5) 输出投影
        y = self.out_proj(y)
        return y

    def _ssm_truncated(self, u):
        # u: [B, T, C]
        B, T, C = u.shape
        device = u.device
        A_cont = -torch.exp(self.A_log).to(device)   # [C, d_state]
        A_mean = A_cont.mean(dim=1)                  # [C]

        L = min(self.top_L, T)
        time_idx = self.time_idx[:, :L].to(device)   # [1, L]
        K = torch.exp(A_mean.unsqueeze(1) * time_idx)  # [C, L]
        K = K.unsqueeze(1)  # [C, 1, L] 作为 depthwise kernel

        u_t = u.transpose(1, 2)  # [B, C, T]
        y = F.conv1d(u_t, K, padding=L - 1, groups=C)  # [B, C, T + L - 1]
        y = y[:, :, :T].transpose(1, 2)  # 对齐到 T，变回 [B, T, C]

        # 残差项
        y = y + u * self.D.unsqueeze(0).unsqueeze(0)
        return y

# ==================== 多尺度时间卷积模块 ====================
class MultiScaleTemporalConv(nn.Module):
    def __init__(self, in_channels=1, out_channels=16, kernel_sizes=[15, 32, 64, 128]):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=(1, k), padding=(0, k // 2), bias=False),
                nn.BatchNorm2d(out_channels),
                nn.SiLU()
            ) for k in kernel_sizes
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * len(kernel_sizes), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        # x: [B, 1, C, T]
        multi_scale_feats = [branch(x) for branch in self.branches]  # list of [B, 16, C, T]
        x = torch.cat(multi_scale_feats, dim=1)  # [B, 16*len(kernels), C, T]
        x = self.fuse(x)                         # [B, 16, C, T]
        return x

# ====================  ====================
class ST_MambaNet(nn.Module):
    def __init__(self, num_channels, seq_length, num_classes, dropout_rate=0.5):
        super().__init__()
        # 多尺度时间卷积
        # self.conv1 = MultiScaleTemporalConv(
        #     in_channels=1,
        #     out_channels=16,
        #     kernel_sizes=[7, 15, 31, 63]  # 可根据采样率适当调整
        # )















        
        # # 单尺度时间卷积
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(16)
        )

        # Mamba_SSM 模块
        self.mamba = MambaBlock(d_model=16, d_state=16, d_conv=4, top_L=256)

        # 深度空间卷积
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(num_channels, 1), bias=False),  # 需要输入高 = num_channels
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(dropout_rate)
        )

        # 可分离卷积
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(1, 16), padding=(0, 8), groups=32, bias=False),
            nn.Conv2d(32, 32, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(dropout_rate)
        )

        # 分类头（动态根据前向推理的展平维度初始化，避免手算 out_size）
        self.classifier = None

    def forward(self, x):
        # x: [B, C, T]
        x = x.unsqueeze(1)              # [B, 1, C, T]
        x = self.conv1(x)               # [B, 16, C, T]

        # ---------- 每个电极通道单独做 Mamba ----------
        # 目标：在时间维上做 Mamba，同时保留 conv2 需要的“高 = C”
        B, F16, C, T = x.shape          # F16=16
        # [B, 16, C, T] -> [B, C, T, 16] -> [B*C, T, 16]
        x_m = x.permute(0, 2, 3, 1).contiguous().view(B * C, T, F16)
        x_m = self.mamba(x_m)           # [B*C, T, 16]
        # 还原：-> [B, C, T, 16] -> [B, 16, C, T]
        x = x_m.view(B, C, T, F16).permute(0, 3, 1, 2).contiguous()
        # --------------------------------------------------------

        x = self.conv2(x)               # 输入高维 = C，kernel=(C,1)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)

        if self.classifier is None:
            self.classifier = nn.Linear(x.shape[1], 2).to(x.device)
        return self.classifier(x)

# ==================== EEG Dataset ====================
class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.clone().detach().float() if torch.is_tensor(X) else torch.tensor(X, dtype=torch.float32)
        self.y = y.clone().detach().long().squeeze() if torch.is_tensor(y) else torch.tensor(y, dtype=torch.long).squeeze()
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ==================== 训练与评估 ====================
def train_model(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(dataloader.dataset)

def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            outputs = model(x)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())
    acc = accuracy_score(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    return acc, kappa, all_preds, all_labels

# ==================== 参数统计 ====================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ==================== 主训练流程 ====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
# data_path = '/home/fafu/lrq/EEG/Multi-scale Mamba/data/2b'
data_path = "D:/eeg/Multi-scale-Mamba/data/2b"
# data_path = "D:/eeg/Multi-scale-Mamba/data/Image-MI"
# data_path = "D:/eeg/Multi-scale-Mamba/data/VR-MI"
# data_path = "D:/eeg/Multi-scale-Mamba/data/Video-MI"
all_results = []
epochs = 50
# 200,300轮
start_time = time.time()
for subject_id in range(1,10):
    print(f"\n===== Training Subject {subject_id} =====")
    train_X, train_y, test_X, test_y = load_bciciv2b_data_single_subject(data_path, subject_id)
    # train_X, train_y, test_X, test_y = load_selfImage_single_subject(data_path, subject_id)
    # train_X, train_y, test_X, test_y = load_selfVedio_single_subject(data_path, subject_id)
    # train_X, train_y, test_X, test_y = load_selfVR_single_subject(data_path, subject_id)

    train_loader = DataLoader(EEGDataset(train_X, train_y), batch_size=64, shuffle=True)
    test_loader = DataLoader(EEGDataset(test_X, test_y), batch_size=64, shuffle=False)

    model = ST_MambaNet(
        num_channels=train_X.shape[1],
        seq_length=train_X.shape[2],
        num_classes=2,
        dropout_rate=0.5
    ).to(device)

    n_params = count_parameters(model)
    print(f"模型总参数量: {n_params:,} ({n_params/1e6:.4f} M)")

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_kappa, best_epoch = 0.0, 0.0, 0
    last_acc, last_kappa = 0.0, 0.0

    for epoch in range(1, epochs + 1):
        train_loss = train_model(model, train_loader, optimizer, criterion, device)
        acc, kappa, _, _ = evaluate_model(model, test_loader, device)

        if acc > best_acc:
            best_acc, best_kappa, best_epoch = acc, kappa, epoch
        if epoch == epochs:
            last_acc, last_kappa = acc, kappa

        # print(f"[Sub {subject_id}] Epoch {epoch:03d} | Loss={train_loss:.4f} | Acc={acc:.4f} | Kappa={kappa:.4f}")
        if epoch % 10 == 0 or epoch == 1:
            print(f"[Sub {subject_id}] Epoch {epoch:03d} | Loss={train_loss:.4f} | Acc={acc:.4f} | Kappa={kappa:.4f}")

    all_results.append({
        'subject': subject_id,
        'best_acc': best_acc,
        'best_kappa': best_kappa,
        'best_epoch': best_epoch,
        'last_acc': last_acc,
        'last_kappa': last_kappa
    })

# ==================== 汇总 ====================
end_time = time.time()
total_time = end_time - start_time
total_epochs = epochs * len(all_results)
avg_epoch_time = total_time / total_epochs

print("\n=== Summary ===")
best_accs = [r['best_acc'] for r in all_results]
best_kappas = [r['best_kappa'] for r in all_results]
last_accs = [r['last_acc'] for r in all_results]
last_kappas = [r['last_kappa'] for r in all_results]

for r in all_results:
    print(
        f"Sub {r['subject']:02d} | "
        f"Best Acc={r['best_acc']:.4f} (Epoch {r['best_epoch']}) | "
        f"Last Acc={r['last_acc']:.4f} | "
        f"Best Kappa={r['best_kappa']:.4f} | "
        f"Last Kappa={r['last_kappa']:.4f}"
    )

print(f"\nAverage Best Accuracy: {np.mean(best_accs):.4f}")
print(f"Average Best Kappa: {np.mean(best_kappas):.4f}")
print(f"Average Last Accuracy: {np.mean(last_accs):.4f}")
print(f"Average Last Kappa: {np.mean(last_kappas):.4f}")
print(f"\n⏱️ 总训练时间: {total_time:.2f} 秒")
print(f"⏳ 平均每个 epoch 时间: {avg_epoch_time:.4f} 秒")
