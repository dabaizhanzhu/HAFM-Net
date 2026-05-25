# -*- coding: utf-8 -*-
import os, argparse, time
import numpy as np
import torch
import torch.nn.functional as F
import cv2

from model import AlignSal
from data import test_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0', help='select gpu id, e.g., 0')
    parser.add_argument('--testsize', type=int, default=384, help='testing size')
    parser.add_argument('--test_path', type=str, required=True, help='path to datasets root (parent folder)')
    parser.add_argument('--dataset_name', type=str, default='', help='folder name of the dataset')
    parser.add_argument('--ckpt', type=str, default='./cpts/AlignSal_last.pth', help='checkpoint path')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    torch.cuda.empty_cache()

    # 1) load modelmodel = AlignSal()
    model = AlignSal()
    print(f'Loading checkpoint: {args.ckpt}')
    state = torch.load(args.ckpt, map_location='cpu')
    model.load_state_dict(state)
    model.cuda().eval()

    # 2) prepare paths (默认使用  .../<dataset_name>/test/{RGB,GT,T} 结构；不存在则退回到 .../<dataset_name>/{RGB,GT,T})
    ds = args.dataset_name
    root = args.test_path
    rgb_root_test   = os.path.join(root, ds, 'test', 'RGB')
    gt_root_test    = os.path.join(root, ds, 'test', 'GT')
    t_root_test     = os.path.join(root, ds, 'test', 'T')
    if not (os.path.isdir(rgb_root_test) and os.path.isdir(gt_root_test) and os.path.isdir(t_root_test)):
        rgb_root_test = os.path.join(root, ds, 'RGB')
        gt_root_test  = os.path.join(root, ds, 'GT')
        t_root_test   = os.path.join(root, ds, 'T')

    save_dir = os.path.join(r'G:\test weather\MYNet', ds)
    os.makedirs(save_dir, exist_ok=True)

    # 3) dataloader
    loader = test_dataset(rgb_root_test, gt_root_test, t_root_test, args.testsize)

    # 4) inference
    times = []
    for _ in range(loader.size):
        image, gt, depth, name, _img_for_post = loader.load_data()

        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)

        image = image.cuda()
        depth = depth.cuda()   # data.py 里已把 T 扩成 3 通道并规范化；不要再 repeat

        t1 = time.time()
        with torch.no_grad():
            # 你的模型 forward 返回 (pred, r4cl, t4cl)；我们只用第一个
            res_tuple = model(image, depth)
            res = res_tuple[0] if isinstance(res_tuple, (tuple, list)) else res_tuple
        t2 = time.time()
        times.append(t2 - t1)

        res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        out_path = os.path.join(save_dir, name if name.endswith('.png') else (os.path.splitext(name)[0] + '.png'))
        print('save img to:', out_path)
        cv2.imwrite(out_path, (res * 255).astype(np.uint8))

    if times:
        avg = float(np.mean(times))
        print('Test Done!')
        print(f'average time: {avg:.03f} s')
        print(f'average FPS : {1.0/avg:.02f} fps')

if __name__ == '__main__':
    main()
