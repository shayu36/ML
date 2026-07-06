"""数据集与增广。模型吃 [0,1] RGB（无 ImageNet 归一化，因无预训练）。"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.io import read_image, ImageReadMode

from .config import CHAR_TO_IDX, TRAIN_IMG_DIR


class RandomLines:
    """在 uint8 CHW 图上画 k 条随机直线，模拟验证码干扰线（针对过拟合的对症增广）。"""

    def __init__(self, kmin=1, kmax=5, width=(1, 3), p=0.9):
        self.kmin, self.kmax = kmin, kmax
        self.wmin, self.wmax = width
        self.p = p

    def __call__(self, img):
        if torch.rand(1).item() > self.p:
            return img
        from PIL import Image, ImageDraw
        pil = Image.fromarray(img.permute(1, 2, 0).contiguous().numpy())
        draw = ImageDraw.Draw(pil)
        H, W = img.shape[1], img.shape[2]
        for _ in range(int(torch.randint(self.kmin, self.kmax + 1, (1,)).item())):
            x1, x2 = torch.randint(0, W, (2,)).tolist()
            y1, y2 = torch.randint(0, H, (2,)).tolist()
            color = tuple(torch.randint(0, 256, (3,)).tolist())
            wdt = int(torch.randint(self.wmin, self.wmax + 1, (1,)).item())
            draw.line([x1, y1, x2, y2], fill=color, width=wdt)
        return torch.from_numpy(np.array(pil)).permute(2, 0, 1)


def build_transforms(img_h, img_w, aug="lines"):
    resize = transforms.Resize((img_h, img_w), antialias=True)
    to_float = transforms.ConvertImageDtype(torch.float)
    pre = []
    post = []  # To_float 之后的增强 (需要 tensor 格式)

    if aug == "lines":
        pre = [
            RandomLines(2, 7, (1, 4), p=0.95),
            transforms.RandomAffine(degrees=4, translate=(0.02, 0.03), scale=(0.92, 1.08)),
        ]
    elif aug == "light":
        pre = [transforms.RandomAffine(degrees=3, translate=(0.01, 0.02), scale=(0.95, 1.05))]

    train_t = transforms.Compose([resize] + pre + [to_float])
    test_t = transforms.Compose([resize, to_float])
    return train_t, test_t


def parse_labels(all_label, color):
    char_labels = [CHAR_TO_IDX[c] for c in all_label]
    is_red = [1.0 if c == "r" else 0.0 for c in color]
    red_chars = "".join(c for c, r in zip(all_label, is_red) if r)
    return char_labels, is_red, red_chars


class ImageDataset(Dataset):
    def __init__(self, data, transform=None):
        self.image_paths = data["image_path"].tolist()
        self.all_labels = data["all_label"].tolist()
        self.colors = data["color"].tolist()
        self.transform = transform
        parsed = [parse_labels(a, c) for a, c in zip(self.all_labels, self.colors)]
        self.char_labels = [p[0] for p in parsed]
        self.is_red = [p[1] for p in parsed]
        self.red_chars = [p[2] for p in parsed]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = read_image(self.image_paths[idx], mode=ImageReadMode.RGB)
        if self.transform is not None:
            img = self.transform(img)
        return (img,
                torch.tensor(self.char_labels[idx], dtype=torch.long),
                torch.tensor(self.is_red[idx], dtype=torch.float32),
                self.red_chars[idx])


def add_lines_mask(img, kmin=2, kmax=7, width=(1, 4)):
    """img uint8 CHW -> (aug uint8 CHW, mask uint8 1HW)。mask=新画线的像素(用于 masked 重建)。"""
    from PIL import Image, ImageDraw
    H, W = img.shape[1], img.shape[2]
    pil = Image.fromarray(img.permute(1, 2, 0).contiguous().numpy())
    mimg = Image.new("L", (W, H), 0)
    d, dm = ImageDraw.Draw(pil), ImageDraw.Draw(mimg)
    for _ in range(int(torch.randint(kmin, kmax + 1, (1,)).item())):
        x1, x2 = torch.randint(0, W, (2,)).tolist()
        y1, y2 = torch.randint(0, H, (2,)).tolist()
        color = tuple(torch.randint(0, 256, (3,)).tolist())
        w = int(torch.randint(width[0], width[1] + 1, (1,)).item())
        d.line([x1, y1, x2, y2], fill=color, width=w)
        dm.line([x1, y1, x2, y2], fill=255, width=w)
    aug = torch.from_numpy(np.array(pil)).permute(2, 0, 1)
    mask = (torch.from_numpy(np.array(mimg)).unsqueeze(0) > 0).to(torch.uint8)
    return aug, mask


class DenoiseDataset(Dataset):
    """返回 (img_aug, char_labels, is_red, red_chars, img_clean, line_mask)。
    img_clean = 原图(含真实线)resize+几何增广；img_aug = 再加 K 条线；mask = 新加线像素。"""

    def __init__(self, data, img_h, img_w, geom_aug=True):
        self.image_paths = data["image_path"].tolist()
        parsed = [parse_labels(a, c) for a, c in zip(data["all_label"].tolist(), data["color"].tolist())]
        self.char_labels = [p[0] for p in parsed]
        self.is_red = [p[1] for p in parsed]
        self.red_chars = [p[2] for p in parsed]
        self.resize = transforms.Resize((img_h, img_w), antialias=True)
        self.geom = transforms.RandomAffine(degrees=4, translate=(0.02, 0.03), scale=(0.92, 1.08)) if geom_aug else None

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = self.resize(read_image(self.image_paths[idx], mode=ImageReadMode.RGB))
        if self.geom is not None:
            img = self.geom(img)
        aug, mask = add_lines_mask(img)
        clean = img.float() / 255.0
        aug = aug.float() / 255.0
        return (aug,
                torch.tensor(self.char_labels[idx], dtype=torch.long),
                torch.tensor(self.is_red[idx], dtype=torch.float32),
                self.red_chars[idx],
                clean, mask.float())


class TestDataset(Dataset):
    def __init__(self, image_names, image_dir, transform=None):
        self.image_names = image_names
        self.image_paths = [os.path.join(image_dir, x) for x in image_names]
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img = read_image(self.image_paths[idx], mode=ImageReadMode.RGB)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.image_names[idx]
