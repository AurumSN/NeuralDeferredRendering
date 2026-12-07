import torch
import torch.nn.functional as F

MAX_PSNR = 100.0


def _check(pred, target, mask):
    if pred.ndim != 4 or pred.shape != target.shape:
        raise ValueError(f"pred and target must both be (B, C, H, W), got {tuple(pred.shape)} and {tuple(target.shape)}")

    if mask is not None and tuple(mask.shape) != (pred.shape[0],) + tuple(pred.shape[2:]):
        raise ValueError(f"mask must be (B, H, W), got {tuple(mask.shape)}")


def mse_per_image(pred, target, mask=None):
    _check(pred, target, mask)
    err = (pred - target) ** 2

    if mask is None:
        return err.mean(dim=(1, 2, 3))

    m = mask.unsqueeze(1).to(err.dtype)

    return (err * m).sum(dim=(1, 2, 3)) / (m.sum(dim=(1, 2, 3)) * pred.shape[1]).clamp_min(1.0)


def psnr(pred, target, mask=None):
    mse = mse_per_image(pred, target, mask)

    return (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).clamp(max=MAX_PSNR)


def _gaussian_kernel(size, sigma, channels, like):
    coords = torch.arange(size, dtype=like.dtype, device=like.device) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()

    return torch.outer(g, g).expand(channels, 1, size, size).contiguous()


def ssim(pred, target, mask=None, window=11, sigma=1.5):
    _check(pred, target, mask)

    if window % 2 == 0 or min(pred.shape[-2:]) < window:
        raise ValueError(f"window must be odd and not larger than the image, got window={window}, image={tuple(pred.shape[-2:])}")

    c = pred.shape[1]
    kernel = _gaussian_kernel(window, sigma, c, pred)

    def blur(t):
        return F.conv2d(t, kernel, groups=c)

    mu_x, mu_y = blur(pred), blur(target)
    var_x = blur(pred * pred) - mu_x ** 2
    var_y = blur(target * target) - mu_y ** 2
    cov = blur(pred * target) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    smap = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    smap = smap.mean(dim=1)

    if mask is None:
        return smap.mean(dim=(1, 2))

    r = window // 2
    m = mask[:, r:-r, r:-r].to(smap.dtype)

    return (smap * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)
