
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from backbone.dfformer import cdfformer_s18, StarReLU, resize_complex_weight

from timm.models.layers.helpers import to_2tuple
from thop import profile
from thop import clever_format



def DWconv3(in_dim, out_dim, stride=1, has_bias=False):
    "3x3 depth-wise convolution with padding"
    return nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=stride, padding=1, groups=out_dim, bias=has_bias)

def DWconv3_BN_ReLU(in_dim, out_dim, stride=1):
    return nn.Sequential(
            DWconv3(in_dim, out_dim, stride),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(),)



class EfficientDynamicFilter(nn.Module):
    def __init__(self, dim, size, act1_layer=StarReLU, act2_layer=nn.Identity, num_filters=4, weight_resize=False,
                 **kwargs):
        super().__init__()
        size = to_2tuple(size)
        self.size = size[0]
        self.filter_size = size[1] // 2 + 1
        self.num_filters = num_filters
        self.dim = dim
        self.med_channels = int(num_filters * dim)
        self.weight_resize = weight_resize
        self.act1 = act1_layer()
        self.complex_weights = nn.Parameter(torch.randn(self.size, self.filter_size, num_filters, 2, dtype=torch.float32) * 0.02) # gfnet
        self.act2 = act2_layer()

        self.pwconv1 = nn.Conv2d(dim, self.med_channels, kernel_size=1, stride=1, padding=0, groups=dim, bias=False)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.bnorm = nn.BatchNorm2d(dim)
        self.Dwconv_ffn = DWconv3(dim, dim)

    def forward(self, x, y):
        B, _, _, _ = x.shape
        shortcut = y + x
        x_norm = self.bnorm(x)
        y_norm = self.bnorm(y)

        f_norm = x_norm + y_norm
        f_pre = self.pwconv1(f_norm)
        routeing = self.max_pool(f_pre).view(B, self.num_filters, -1).softmax(dim=1)

        f_norm = self.act1(f_norm)
        f_float = f_norm.to(torch.float32)

        f_fft = torch.fft.rfft2(f_float, dim=(2, 3), norm='ortho')

        if self.weight_resize:
            complex_weights = resize_complex_weight(self.complex_weights, f_fft.shape[2],
                                                    f_fft.shape[3])
            complex_weights = torch.view_as_complex(complex_weights.contiguous())
        else:
            complex_weights = torch.view_as_complex(self.complex_weights)
        routeing = routeing.to(torch.complex64)
        weight = torch.einsum('bfc,hwf->bchw', routeing, complex_weights)
        f_fft = f_fft * weight
        f = torch.fft.irfft2(f_fft, dim=(2, 3), norm='ortho')
        f = self.act2(f)
        f = f + shortcut

        f_ffn = self.bnorm(f)
        f_ffn = self.Dwconv_ffn(f_ffn)
        f = f + f_ffn

        return f


class AlignSal(nn.Module):
    def __init__(self):
        super(AlignSal, self).__init__()
        # encoder
        self.encoder0 = cdfformer_s18()
        self.encoder1 = cdfformer_s18()#CDFFormer-18S主干网络
        # self.encoder = mobilenet_v2()#MobileNetV2主干网络
        #邻接尺度融合模块
        self.hsaRGB1 = HSA(64, 64 << 1, 96)
        self.hsaT1 = HSA(64, 64 << 1, 96)

        self.hsaRGB2 = HSA(128, 320 , 48)
        self.hsaT2 = HSA(128, 320, 48)

        self.hsaRGB3 = HSA(320, 512 , 24)
        self.hsaT3 = HSA(320, 512 , 24)

        self.fcm0 = FCM(512, 512)
        self.fcm1 = FCM(64, 64)     # for f1
        self.fcm2 = FCM(128, 128)   # for f2
        self.fcm3 = FCM(320, 320)   # for f3

        #SAF模块
        self.EDF4 = EfficientDynamicFilter(512, 12)
        self.EDF3 = EfficientDynamicFilter(320, 24)
        self.EDF2 = EfficientDynamicFilter(128, 48)
        self.EDF1 = EfficientDynamicFilter(64, 96)

        # decoder
        self.upsample1 = nn.Sequential(DWconv3_BN_ReLU(124, 31),
                                       nn.UpsamplingBilinear2d(scale_factor=2, ))
        self.upsample2 = nn.Sequential(DWconv3_BN_ReLU(240, 60),
                                       nn.UpsamplingBilinear2d(scale_factor=2, ))
        self.upsample3 = nn.Sequential(DWconv3_BN_ReLU(448, 112),
                                       nn.UpsamplingBilinear2d(scale_factor=2, ))
        self.upsample4 = nn.Sequential(DWconv3_BN_ReLU(512, 128),
                                       nn.UpsamplingBilinear2d(scale_factor=2, ))

        self.up8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.up4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.S4 = nn.Conv2d(144, 1, 3, stride=1, padding=1)
        self.S3 = nn.Conv2d(132, 1, 3, stride=1, padding=1)
        self.S2 = nn.Conv2d(156, 1, 3, stride=1, padding=1)
        self.S1 = nn.Conv2d(132, 1, 3, stride=1, padding=1)

        self.dwconv512_r = nn.Conv2d(512, 1, kernel_size=3, stride=1, padding=1, groups=1, bias=False)
        self.dwconv512_t = nn.Conv2d(512, 1, kernel_size=3, stride=1, padding=1, groups=1, bias=False)

        self.pred = nn.Conv2d(31, 1, kernel_size=3, stride=1, padding=1, groups=1, bias=False)
        self.pred3 = nn.Conv2d(112, 1, kernel_size=1, stride=1, padding=0)  # 处理 F3
        self.pred2 = nn.Conv2d(60, 1, kernel_size=1, stride=1, padding=0)  # 处理 F2
        #临界尺度 11.12加入邻接尺度融合模块




    def forward(self, rgb, thermal,):
        r = self.encoder0(rgb)
        r1 = r[0]
        r2 = r[1]
        r3 = r[2]
        r4 = r[3]

        t = self.encoder1(thermal)
        t1 = t[0]
        t2 = t[1]
        t3 = t[2]
        t4 = t[3]

        #邻接尺度融合
        r1 = self.hsaRGB1(r1,r2)
        r2 = self.hsaRGB2(r2,r3)
        r3 = self.hsaRGB3(r3,r4)
        r4 = r4
        t1 = self.hsaT1(t1,t2)
        t2 = self.hsaT2(t2,t3)
        t3 = self.hsaT3(t3,t4)
        t4 = t4

        # Fusion Part
        f1 = self.EDF1(r1, t1)
        f2 = self.EDF2(r2, t2)
        f3 = self.EDF3(r3, t3)
        f4 = self.EDF4(r4, t4)

        f4 = self.fcm0(f4)
        f1 = self.fcm1(f1)
        f2 = self.fcm2(f2)
        f3 = self.fcm3(f3)
        # Decoder
        F4 = self.upsample4(f4)
        F3 = torch.cat((f3, F4), dim=1)
        F3 = self.upsample3(F3)
        F2 = torch.cat((f2, F3), dim=1)
        F2 = self.upsample2(F2)
        F1 = torch.cat((f1, F2), dim=1)
        F1 = self.upsample1(F1)
        # F3 = self.up4(F3)
        # F2 = self.up2(F2)
        # saliency prediction
        out = self.pred(F1)

        # return out, r4_cl, t4_cl
        return out

    def load_pre(self, pre_model):
        self.rgb_feature.load_state_dict(torch.load(pre_model), strict=False)
        print(f"RGB loading pre_model ${pre_model}")
        self.depth_feature.load_state_dict(torch.load(pre_model), strict=False)
        print(f"Depth loading pre_model ${pre_model}")

#邻接尺度融合模块
class HSA(nn.Module):

    def __init__(self, feature1, feature2, size1):
        super(HSA, self).__init__()
        self.size = size1
        self.conv1 = nn.Conv2d(feature1, feature1, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(feature1 * 2, feature1, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv3 = nn.Conv2d(feature2, feature1, kernel_size=1, stride=1, padding=0)
        self.upSampling2x2 = nn.ConvTranspose2d(
            feature2,
            feature1,
            kernel_size=2,
            stride=2)

        self.Bach = nn.BatchNorm2d(feature1)
        self.countr = 1
        self.countd = 1

    def CrossScaleFusion(self, mol1, mol2):
        c4 = mol1
        c4_lat = self.conv1(c4)

        # upsample x2
        c5 = mol2
        c5_lat = self.upSampling2x2(c5)
        c5_lat = self.relu1(c5_lat)

        c_glb = torch.cat((c4_lat, c5_lat), dim=1)
        c_glb = self.conv2(c_glb)
        c_glb = self.Bach(c_glb)

        c_glb_lat2 = self.conv3(self.avg_pool(c5))
        c_glb_lat2 = F.softmax(c_glb_lat2, dim=1)
        out = (c_glb * c_glb_lat2)
        return out

    def forward(self, mol1, mol2):
        rgb = self.CrossScaleFusion(mol1, mol2)
        return rgb

# --------- minimal dependencies (self-contained) ---------
class Conv(nn.Module):
    """Conv2d + BN + SiLU (common lightweight conv block)"""
    def __init__(self, c1, c2, k=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Spatial(nn.Module):
    """Spatial attention: Conv1x1 -> Sigmoid -> [B,1,H,W]"""
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.conv(x))  # [B,1,H,W]


class Channel(nn.Module):
    """Channel attention (SE-like): GAP -> 1x1 Conv -> Sigmoid -> [B,C,1,1]"""
    def __init__(self, c):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.conv(self.gap(x)))  # [B,C,1,1]


# --------- your FCM module (as provided) ---------
class FCM(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.one = dim // 4
        self.two = dim - dim // 4
        self.conv1 = Conv(dim // 4, dim // 4, 3, 1, 1)
        self.conv12 = Conv(dim // 4, dim // 4, 3, 1, 1)
        self.conv123 = Conv(dim // 4, dim, 1, 1)

        self.conv2 = Conv(dim - dim // 4, dim, 1, 1)
        self.conv3 = Conv(dim, dim, 1, 1)   # 注意：这里输出仍是 dim（dim_out 在你代码里没用到）
        self.spatial = Spatial(dim)
        self.channel = Channel(dim)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.one, self.two], dim=1)
        x3 = self.conv1(x1)
        x3 = self.conv12(x3)
        x3 = self.conv123(x3)
        x4 = self.conv2(x2)
        x33 = self.spatial(x4) * x3
        x44 = self.channel(x3) * x4
        x5 = x33 + x44
        x5 = self.conv3(x5)
        return x5



if __name__ == '__main__':
    import os
    from PIL import Image
    from torchvision import transforms

    # =========================
    # 直接在这里修改你的输入输出路径
    # =========================
    rgb_path = r'F:\data\UAV-RGB-T-2400\UAV RGB-T 2400\test\RGB\124.jpg'          # RGB图路径100 120 124
    thermal_path = r'F:\data\UAV-RGB-T-2400\UAV RGB-T 2400\test\T\124.jpg'        # 热红外图路径
    weight_path = r'F:\SODcode\paper code\MYNet\cpts\AlignSal_best_25.pth'     # 权重路径46 30 25
    save_path = r'G:\FIG5\2c'                  # 结果保存路径

    input_size = 384         # 输入尺寸
    calc_flops = False       # 是否计算FLOPs和参数量，True/False
    # =========================

    def load_image(img_path, size=None):
        img = Image.open(img_path).convert('RGB')
        if size is not None:
            img = img.resize((size, size), Image.BILINEAR)

        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        img = transform(img).unsqueeze(0)   # [1, 3, H, W]
        return img


    def save_prediction(pred, save_path):
        import os

        # pred: [1,1,H,W] or compatible
        if isinstance(pred, (list, tuple)):
            pred = pred[0]

        pred = torch.sigmoid(pred)
        pred = pred.squeeze().detach().cpu().numpy()

        pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        pred = (pred * 255).astype('uint8')

        # 如果没有后缀，默认补成 .png
        root, ext = os.path.splitext(save_path)
        if ext == '':
            save_path = save_path + '.png'

        Image.fromarray(pred).save(save_path)
        print('Result saved to:', save_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    # 检查文件是否存在
    if not os.path.exists(rgb_path):
        raise FileNotFoundError('RGB image not found: {}'.format(rgb_path))
    if not os.path.exists(thermal_path):
        raise FileNotFoundError('Thermal image not found: {}'.format(thermal_path))
    if not os.path.exists(weight_path):
        raise FileNotFoundError('Weight file not found: {}'.format(weight_path))

    # 加载模型
    model = AlignSal().to(device)
    checkpoint = torch.load(weight_path, map_location=device)

    # 兼容常见权重格式
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            checkpoint = checkpoint['state_dict']
        elif 'model' in checkpoint:
            checkpoint = checkpoint['model']

    # 去掉 DataParallel 训练时可能带的 module. 前缀
    new_checkpoint = {}
    for k, v in checkpoint.items():
        if k.startswith('module.'):
            new_checkpoint[k[7:]] = v
        else:
            new_checkpoint[k] = v

    model.load_state_dict(new_checkpoint, strict=False)
    model.eval()
    print('Model weights loaded successfully.')

    # 读取图片
    rgb = load_image(rgb_path, input_size).to(device)
    thermal = load_image(thermal_path, input_size).to(device)

    # 推理
    with torch.no_grad():
        pred = model(rgb, thermal)

    # 保存结果
    save_prediction(pred, save_path)

    # 计算 FLOPs / Params
    if calc_flops:
        flops, params = profile(model, inputs=(rgb, thermal))
        flops, params = clever_format([flops, params], '%.3f')
        print('FLOPs:', flops)
        print('Params:', params)