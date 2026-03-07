import cv2
import numpy as np
import os

# 结果路径
result_dir = "results"
# 拼接对比图的保存位置
comparison_path = os.path.join(result_dir, "model_comparison.png")

# 读取生成的图片
# 请确保之前 inference.py 生成的文件名与此一致
lr = cv2.imread(os.path.join(result_dir, "lr.png"))
bicubic = cv2.imread(os.path.join(result_dir, "bicubic.png"))
edsr = cv2.imread(os.path.join(result_dir, "edsr.png"))
hr = cv2.imread(os.path.join(result_dir, "hr.png"))

# 为了拼接，我们需要将低分辨率图放大到与 HR 一致的尺寸
lr_resized = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_NEAREST)

# 定义添加文字的函数
def add_label(img, text):
    output = img.copy()
    cv2.putText(output, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return output

# 为每张图打上标签
imgs = [
    add_label(lr_resized, "Low Res (Input)"),
    add_label(bicubic, "Bicubic Baseline"),
    add_label(edsr, "EDSR Result"),
    add_label(hr, "Ground Truth (HR)")
]

# 2x2 矩阵拼接
top_row = np.hstack((imgs[0], imgs[1]))
bottom_row = np.hstack((imgs[2], imgs[3]))
final_comparison = np.vstack((top_row, bottom_row))

# 保存最终对比图
cv2.imwrite(comparison_path, final_comparison)
print(f"对比图已合成: {comparison_path}")