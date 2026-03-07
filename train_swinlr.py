import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms.functional import resize
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure
from tqdm import tqdm

# ---------------------------
# 1️⃣ 设置 OMP_NUM_THREADS 避免 libgomp 警告
# ---------------------------
os.environ["OMP_NUM_THREADS"] = "1"

# ---------------------------
# 2️⃣ 添加 SwinIR 仓库路径
# ---------------------------
# 假设你已经 clone 了 SwinIR 仓库到 sr_project/SwinIR
sys.path.append("SwinIR")
from models.network_swinir import SwinIR

# ---------------------------
# 3️⃣ 超参数
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
scale = 2
epochs = 6
batch_size = 2
lr = 1e-4
patch_size = 96
train_dir = "data/DIV2K_train_HR"
val_dir = "data/DIV2K_valid_HR"

# ---------------------------
# 4️⃣ 数据集
# ---------------------------
class DIV2KDataset(Dataset):
    def __init__(self, root_dir):
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"找不到路径: {root_dir}")
        self.files = [os.path.join(root_dir, x) for x in os.listdir(root_dir) if x.endswith('.png')]
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hr = Image.open(self.files[idx]).convert("RGB")
        # 随机裁剪
        i = torch.randint(0, hr.height - patch_size, (1,)).item()
        j = torch.randint(0, hr.width - patch_size, (1,)).item()
        hr = hr.crop((j, i, j + patch_size, i + patch_size))
        hr = self.transform(hr)
        lr_img = resize(hr, [patch_size // scale, patch_size // scale], antialias=True)
        return lr_img, hr

# ---------------------------
# 5️⃣ 初始化 SwinIR 模型
# ---------------------------
model = SwinIR(
    upscale=scale,
    img_size=patch_size,
    window_size=8,
    img_channel=3,
    embed_dim=60,
    depths=[6,6,6,6],
    num_heads=[6,6,6,6],
    mlp_ratio=2,
    upsampler='pixelshuffle'
).to(device)

criterion = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=lr)
ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

def calc_psnr(sr, hr):
    mse = torch.mean((sr - hr) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# ---------------------------
# 6️⃣ 训练循环
# ---------------------------
best_psnr = 0
print("正在使用官方 SwinIR 训练...")

for epoch in range(epochs):
    model.train()
    train_loader = DataLoader(DIV2KDataset(train_dir), batch_size=batch_size, shuffle=True)
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
    for lr_img, hr_img in pbar:
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)
        sr = model(lr_img)
        loss = criterion(sr, hr_img)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.set_postfix(Loss=f"{loss.item():.4f}")

    # 验证
    model.eval()
    val_loader = DataLoader(DIV2KDataset(val_dir), batch_size=1, shuffle=False)
    total_psnr, total_ssim = 0, 0
    with torch.no_grad():
        for lr_img, hr_img in val_loader:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            sr = model(lr_img)
            total_psnr += calc_psnr(sr, hr_img).item()
            total_ssim += ssim_metric(sr, hr_img).item()

    avg_psnr = total_psnr / len(val_loader)
    avg_ssim = total_ssim / len(val_loader)
    print(f"轮次 {epoch+1} | PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f}")

    if avg_psnr > best_psnr:
        best_psnr = avg_psnr
        torch.save(model.state_dict(), "best_swinir.pth")
        print(">>> 保存最佳模型")

print("训练完成！")
