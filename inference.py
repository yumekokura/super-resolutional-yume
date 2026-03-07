import torch
import cv2
import os
from torchvision import transforms
from torchsr.models import edsr

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型
model = edsr(scale=2, pretrained=False)
model.load_state_dict(torch.load("best_edsr.pth"))
model = model.to(device)
model.eval()

transform = transforms.ToTensor()

input_path = "data/DIV2K_valid_HR/0801.png"
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

img = cv2.imread(input_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w = img.shape[:2]

# 生成低分辨率
lr = cv2.resize(img, (w//2, h//2), interpolation=cv2.INTER_CUBIC)

# bicubic恢复
bicubic = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)

# 模型推理
lr_tensor = transform(lr).unsqueeze(0).to(device)

with torch.no_grad():
    sr = model(lr_tensor)

sr = sr.squeeze().cpu().clamp(0,1).numpy().transpose(1,2,0)
sr = (sr*255).astype("uint8")

# 保存图片
cv2.imwrite(os.path.join(output_dir,"lr.png"), cv2.cvtColor(lr,cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(output_dir,"bicubic.png"), cv2.cvtColor(bicubic,cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(output_dir,"edsr.png"), cv2.cvtColor(sr,cv2.COLOR_RGB2BGR))
cv2.imwrite(os.path.join(output_dir,"hr.png"), cv2.cvtColor(img,cv2.COLOR_RGB2BGR))

print("Saved results to results/")
