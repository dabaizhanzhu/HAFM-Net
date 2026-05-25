import os
from PIL import Image, ImageEnhance
import torch.utils.data as data
import torchvision.transforms.functional as TF
import random
import numpy as np
import torchvision.transforms as transforms


# --------------------- 数据增强函数 ---------------------
def cv_random_flip(img, label, depth):
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
        depth = depth.transpose(Image.FLIP_LEFT_RIGHT)
    return img, label, depth


def randomRotation(image, label, depth):
    mode = Image.BICUBIC
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        image = image.rotate(random_angle, mode)
        label = label.rotate(random_angle, mode)
        depth = depth.rotate(random_angle, mode)
    return image, label, depth


def colorEnhance(image):
    bright_intensity = random.uniform(0.7, 1.3)
    contrast_intensity = random.uniform(0.7, 1.3)
    color_intensity = random.uniform(0.7, 1.3)
    sharp_intensity = random.uniform(0.7, 1.3)
    image = ImageEnhance.Brightness(image).enhance(bright_intensity)
    image = ImageEnhance.Contrast(image).enhance(contrast_intensity)
    image = ImageEnhance.Color(image).enhance(color_intensity)
    image = ImageEnhance.Sharpness(image).enhance(sharp_intensity)
    return image


def randomPeper(img):
    img = np.array(img)
    noiseNum = int(0.0015 * img.shape[0] * img.shape[1])
    for i in range(noiseNum):
        randX = random.randint(0, img.shape[0] - 1)
        randY = random.randint(0, img.shape[1] - 1)
        img[randX, randY] = 0 if random.randint(0, 1) == 0 else 255
    return Image.fromarray(img)


# --------------------- Dataset ---------------------
class SalObjDataset(data.Dataset):
    def __init__(self, image_root, gt_root, depth_root, trainsize):
        self.trainsize = trainsize
        self.images = [os.path.join(image_root, f) for f in os.listdir(image_root)
                       if f.endswith(('.jpg', '.png'))]
        self.gts = [os.path.join(gt_root, f) for f in os.listdir(gt_root)
                    if f.endswith(('.jpg', '.png'))]
        self.depths = [os.path.join(depth_root, f) for f in os.listdir(depth_root)
                       if f.endswith(('.jpg', '.png', '.bmp'))]
        self.images.sort()
        self.gts.sort()
        self.depths.sort()
        self.filter_files()
        self.size = len(self.images)

    def __getitem__(self, index):
        image = self.rgb_loader(self.images[index])
        gt = self.binary_loader(self.gts[index])
        depth = self.binary_loader(self.depths[index])

        # 同步增强
        image, gt, depth = cv_random_flip(image, gt, depth)
        image, gt, depth = randomRotation(image, gt, depth)
        image = colorEnhance(image)
        depth = colorEnhance(depth)
        gt = randomPeper(gt)

        # Resize 一致
        size = (self.trainsize, self.trainsize)
        image = image.resize(size, Image.BILINEAR)
        depth = depth.resize(size, Image.BILINEAR)
        gt = gt.resize(size, Image.NEAREST)

        # 转 tensor
        image = TF.to_tensor(image)
        depth = TF.to_tensor(depth)
        gt = TF.to_tensor(gt)

        # ✅ 若 depth 是单通道，扩展为三通道
        if depth.shape[0] == 1:
            depth = depth.repeat(3, 1, 1)

        # 归一化 RGB 和 Depth
        image = TF.normalize(image, [0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
        depth = TF.normalize(depth, [0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])

        return image, gt, depth

    def filter_files(self):
        imgs, gts, deps = [], [], []
        for img_p, gt_p, dep_p in zip(self.images, self.gts, self.depths):
            if os.path.exists(img_p) and os.path.exists(gt_p) and os.path.exists(dep_p):
                imgs.append(img_p)
                gts.append(gt_p)
                deps.append(dep_p)
        self.images, self.gts, self.depths = imgs, gts, deps

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            return Image.open(f).convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            return Image.open(f).convert('L')

    def __len__(self):
        return self.size


# --------------------- Dataloader ---------------------
def get_loader(image_root, gt_root, depth_root, batchsize, trainsize,
               shuffle=False, num_workers=0, pin_memory=True):
    dataset = SalObjDataset(image_root, gt_root, depth_root, trainsize)
    data_loader = data.DataLoader(dataset=dataset, batch_size=batchsize,
                                  shuffle=shuffle, num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader


# --------------------- Test dataset ---------------------
class test_dataset:
    def __init__(self, image_root, gt_root, depth_root, testsize):
        self.testsize = testsize
        self.images = [os.path.join(image_root, f) for f in os.listdir(image_root)
                       if f.endswith(('.jpg', '.png'))]
        self.gts = [os.path.join(gt_root, f) for f in os.listdir(gt_root)
                    if f.endswith(('.jpg', '.png'))]
        self.depths = [os.path.join(depth_root, f) for f in os.listdir(depth_root)
                       if f.endswith(('.jpg', '.png', '.bmp'))]
        self.images.sort()
        self.gts.sort()
        self.depths.sort()

        assert len(self.images) > 0, f"No test images found in: {image_root}"
        assert len(self.gts) > 0, f"No test gts found in: {gt_root}"
        assert len(self.depths) > 0, f"No test depth files found in: {depth_root}"
        assert len(self.images) == len(self.gts) == len(self.depths),             f"Test dataset size mismatch: images={len(self.images)}, gts={len(self.gts)}, depths={len(self.depths)}"

        self.transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])])
        self.gt_transform = transforms.ToTensor()
        self.depth_transform = transforms.Compose([
            transforms.Resize((self.testsize, self.testsize)),
            transforms.ToTensor()])
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        if self.index >= self.size:
            raise IndexError(
                f"test_dataset index out of range: index={self.index}, size={self.size}. "
                f"Please reset test_loader.index = 0 before a new evaluation."
            )

        image = self.rgb_loader(self.images[self.index])
        gt = self.binary_loader(self.gts[self.index])
        depth = self.binary_loader(self.depths[self.index])

        image = self.transform(image).unsqueeze(0)
        depth = self.depth_transform(depth)
        # ✅ 若 depth 是单通道，则重复三次通道
        if depth.shape[0] == 1:
            depth = depth.repeat(3, 1, 1)
        depth = TF.normalize(depth, [0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]).unsqueeze(0)

        name = os.path.basename(self.images[self.index])
        self.index += 1
        return image, gt, depth, name, np.array(Image.open(self.images[self.index - 1]))

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            return Image.open(f).convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            return Image.open(f).convert('L')
