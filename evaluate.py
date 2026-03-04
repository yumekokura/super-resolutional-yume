import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms.functional import resize
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchsr.models import edsr

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

scale = 2
val_dir = "data/DIV2K_valid_HR"

# ----------------------
# 数据集
# ----------------------
class ValDataset(torch.utils.data.Dataset):
    def __init__(self, root):
        self.files = [os.path.join(root, x) for x in os.listdir(root)]
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hr = Image.open(self.files[idx]).convert("RGB")
        hr = self.transform(hr)

        lr = resize(hr, [hr.shape[1] // scale, hr.shape[2] // scale])
        bicubic = resize(lr, [hr.shape[1], hr.shape[2]])

        return lr, hr, bicubic

val_loader = DataLoader(ValDataset(val_dir), batch_size=1, shuffle=False)

# ----------------------
# 加载模型
# ----------------------
model = edsr(scale=scale).to(device)
model.load_state_dict(torch.load("best_edsr.pth"))
model.eval()

ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

def calc_psnr(sr, hr):
    mse = torch.mean((sr - hr) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# ----------------------
# 评估
# ----------------------
edsr_psnr = 0
edsr_ssim = 0
bicubic_psnr = 0
bicubic_ssim = 0

with torch.no_grad():
    for lr, hr, bicubic in val_loader:
        lr = lr.to(device)
        hr = hr.to(device)
        bicubic = bicubic.to(device)

        sr = model(lr)

        edsr_psnr += calc_psnr(sr, hr).item()
        edsr_ssim += ssim_metric(sr, hr).item()

        bicubic_psnr += calc_psnr(bicubic, hr).item()
        bicubic_ssim += ssim_metric(bicubic, hr).item()

edsr_psnr /= len(val_loader)
edsr_ssim /= len(val_loader)
bicubic_psnr /= len(val_loader)
bicubic_ssim /= len(val_loader)

print("===== Evaluation Result =====")
print(f"Bicubic  PSNR: {bicubic_psnr:.2f} | SSIM: {bicubic_ssim:.4f}")
print(f"EDSR     PSNR: {edsr_psnr:.2f} | SSIM: {edsr_ssim:.4f}")
