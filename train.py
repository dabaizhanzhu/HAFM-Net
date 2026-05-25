# -*- coding: utf-8 -*-
import os
import random
import numpy as np
from datetime import datetime
import logging
import gc

import torch
import torch.nn.functional as F
from torchvision.utils import make_grid
from tensorboardX import SummaryWriter

from model import AlignSal
from data import get_loader, test_dataset
from utils import clip_gradient, adjust_lr
from options import opt

# 如果你暂时不用对比学习，可以留着不影响运行（但不要在 print/log 里强行打印 cl_loss）
from SCAL import ContrastiveLossWithConv


gc.collect()
torch.cuda.empty_cache()

# 可留着：目前脚本里没用到它，不会影响运行
cl_loss_fn = ContrastiveLossWithConv(k=3, temperature=0.07, threshold=0.4)


def bce_iou_loss(pred, mask):
    size = pred.size()[2:]
    mask = F.interpolate(mask, size=size, mode='bilinear', align_corners=False)
    wbce = F.binary_cross_entropy_with_logits(pred, mask)
    pred = torch.sigmoid(pred)
    inter = (pred * mask).sum(dim=(2, 3))
    union = (pred + mask).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def seed_torch(seed=42):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True


seed_torch()

# set the path
image_root = opt.rgb_root
gt_root = opt.gt_root
depth_root = opt.depth_root

test_image_root = opt.test_rgb_root
test_gt_root = opt.test_gt_root
test_depth_root = opt.test_depth_root

save_path = opt.save_path
if not os.path.exists(save_path):
    os.makedirs(save_path)

logging.basicConfig(
    filename=os.path.join(save_path, "AlignSal.log"),
    format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
    level=logging.INFO,
    filemode='a',
    datefmt='%Y-%m-%d %I:%M:%S %p'
)
logging.info("AlignSal-Train")

# build the model
model = AlignSal()

# load gpu
gpu_num = torch.cuda.device_count()
if gpu_num == 1:
    print("Use Single GPU -", opt.gpu_id)
elif gpu_num > 1:
    print("Use multiple GPUs -", opt.gpu_id)
    model = torch.nn.DataParallel(model)

model.cuda()

# load weights (optional)
if opt.load is not None:
    # 兼容单卡/多卡
    if hasattr(model, "module"):
        model.module.load_pre(opt.load)
    else:
        model.load_pre(opt.load)
    print("load model from", opt.load)

# params count
num_params = sum(p.numel() for p in model.parameters())
logging.info("Total Parameters (For Reference): {}".format(num_params))
print("Total Parameters (For Reference): {}".format(num_params))

optimizer = torch.optim.Adam(model.parameters(), opt.lr)

# load data
print("load data...")
train_loader = get_loader(image_root, gt_root, depth_root,
                          batchsize=opt.batchsize, trainsize=opt.trainsize)
test_loader = test_dataset(test_image_root, test_gt_root, test_depth_root, opt.trainsize)
total_step = len(train_loader)

logging.info("Config")
logging.info(
    f'epoch:{opt.epoch}; lr:{opt.lr}; batchsize:{opt.batchsize}; trainsize:{opt.trainsize}; '
    f'clip:{opt.clip}; decay_rate:{opt.decay_rate}; load:{opt.load}; save_path:{save_path}; '
    f'decay_epoch:{opt.decay_epoch}'
)

step = 0
writer = SummaryWriter(os.path.join(save_path, "summary"))
best_mae = 1e9
best_epoch = 0
best_model_count = 1


def _get_state_dict(m):
    """兼容 DataParallel 保存"""
    return m.module.state_dict() if hasattr(m, "module") else m.state_dict()


def train_one_epoch(train_loader, model, optimizer, epoch):
    global step
    model.train()
    loss_all = 0.0
    epoch_step = 0

    for i, (images, gts, depth) in enumerate(train_loader, start=1):
        optimizer.zero_grad(set_to_none=True)

        images = images.cuda(non_blocking=True)
        gts = gts.cuda(non_blocking=True)
        depth = depth.cuda(non_blocking=True)  # 不要 repeat！Dataset 已保证是 3 通道

        # forward
        s = model(images, depth)

        sal_loss = bce_iou_loss(s, gts)
        loss = sal_loss

        loss.backward()
        clip_gradient(optimizer, opt.clip)
        optimizer.step()

        step += 1
        epoch_step += 1
        loss_all += float(loss.item())

        if i % 100 == 0 or i == total_step or i == 1:
            lr = optimizer.state_dict()['param_groups'][0]['lr']
            mem = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

            print(f"{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], "
                  f"Step [{i:04d}/{total_step:04d}], LR:{lr:.7f} || "
                  f"sal_loss:{sal_loss.item():.4f} (mem {mem:.0f}MB)")

            logging.info(
                f"#TRAIN#:Epoch [{epoch:03d}/{opt.epoch:03d}], Step [{i:04d}/{total_step:04d}], "
                f"LR:{lr:.7f}, sal_loss:{sal_loss.item():.4f}, mem_use:{mem:.0f}MB"
            )

            writer.add_scalar("Loss/step", loss.item(), global_step=step)

            # tensorboard image
            grid_image = make_grid(images[0].detach().cpu(), 1, normalize=True)
            writer.add_image("RGB", grid_image, step)

            grid_gt = make_grid(gts[0].detach().cpu(), 1, normalize=True)
            writer.add_image("Ground_truth", grid_gt, step)

            res = s[0].detach().sigmoid().cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            writer.add_image("res", torch.tensor(res), step, dataformats="HW")

    loss_avg = loss_all / max(epoch_step, 1)
    logging.info(f"#TRAIN#:Epoch [{epoch:03d}/{opt.epoch:03d}], Loss_AVG: {loss_avg:.4f}")
    writer.add_scalar("Loss/epoch", loss_avg, global_step=epoch)

    # save every 10 epochs
    if epoch % 10 == 0:
        torch.save(_get_state_dict(model), os.path.join(save_path, f"AlignSal_{epoch}.pth"))


@torch.no_grad()
def evaluate(test_loader, model, epoch):
    global best_mae, best_epoch, best_model_count
    model.eval()

    # 每次验证前重置索引，避免上一个 epoch 验证结束后 index 越界
    test_loader.index = 0

    mae_sum = 0.0
    for _ in range(test_loader.size):
        image, gt, depth, name, img_for_post = test_loader.load_data()

        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)

        image = image.cuda(non_blocking=True)
        depth = depth.cuda(non_blocking=True)

        res = model(image, depth)  # 你的 AlignSal.forward() 只返回 out
        res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)  # upsample -> interpolate :contentReference[oaicite:3]{index=3}
        res = res.sigmoid().cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        mae_sum += np.mean(np.abs(res - gt))

    mae = mae_sum / max(test_loader.size, 1)
    writer.add_scalar("MAE", torch.tensor(mae), global_step=epoch)

    print(f"Epoch: {epoch} MAE: {mae:.6f} #### bestMAE: {best_mae:.6f} bestEpoch: {best_epoch}")

    if mae < best_mae:
        best_mae = mae
        best_epoch = epoch
        torch.save(_get_state_dict(model), os.path.join(save_path, f"AlignSal_best_{best_model_count}.pth"))
        print(f"Saved best model: AlignSal_best_{best_model_count}.pth")
        best_model_count += 1

    logging.info(f"#TEST#:Epoch:{epoch} MAE:{mae:.6f} bestEpoch:{best_epoch} bestMAE:{best_mae:.6f}")


if __name__ == "__main__":
    print("Start train...")
    for epoch in range(1, opt.epoch):
        cur_lr = adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
        writer.add_scalar("learning_rate", cur_lr, global_step=epoch)

        train_one_epoch(train_loader, model, optimizer, epoch)
        evaluate(test_loader, model, epoch)
