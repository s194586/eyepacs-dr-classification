"""Deterministic, field-preserving augmentation on the V15 512-pixel crop."""
import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def enhance(rgb, field, seed, update):
    generator = torch.Generator(device="cpu").manual_seed(seed + 170_000 + update)
    u = torch.rand((len(rgb), 13), generator=generator).to(rgb.device)
    flip = u[:, 0] < .5
    use_affine = u[:, 1] < .7
    angle = torch.where(use_affine, (2 * u[:, 2] - 1) * (math.pi / 18), 0.)
    offset = torch.where(use_affine[:, None], (2 * u[:, 3:5] - 1) * .04, 0.)
    scale = torch.where(use_affine, .95 + .1 * u[:, 5], 1.)
    c, s = angle.cos() * scale, angle.sin() * scale
    matrix = torch.stack((c, -s, s, c), dim=1).reshape(-1, 2, 2)

    # Count retained source mask pixels. This measures clipping independently of
    # scale and avoids penalizing a fully visible field when it gets smaller.
    forward = F.affine_grid(torch.cat((matrix, offset[..., None]), dim=2),
                            rgb.shape, align_corners=False)
    inside = (forward.abs() <= 1).all(-1)
    retained = (inside & field).sum((-2, -1)) / field.sum((-2, -1)).clamp_min(1)
    accepted = use_affine & (retained >= .98) & field.any(dim=(-2, -1))
    inverse = matrix.transpose(1, 2) / scale[:, None, None].square()
    theta = torch.cat((inverse, -(inverse @ offset[..., None])), dim=2)
    identity = torch.eye(2, 3, device=rgb.device).expand_as(theta)
    grid = F.affine_grid(torch.where(accepted[:, None, None], theta, identity),
                         rgb.shape, align_corners=False)
    warped = F.grid_sample(rgb, grid, mode="bilinear", align_corners=False)
    mask = F.grid_sample(field[:, None].float(), grid, mode="nearest",
                         align_corners=False)[:, 0].bool()
    accepted &= mask.any(dim=(-2, -1)) & torch.isfinite(warped).flatten(1).all(1)
    warped = torch.where(accepted[:, None, None, None], warped, rgb)
    mask = torch.where(accepted[:, None, None], mask, field)
    warped = torch.where(flip[:, None, None, None], warped.flip(-1), warped)
    mask = torch.where(flip[:, None, None], mask.flip(-1), mask)

    # Use the retinal field mean for contrast, and leave the background unchanged.
    photometric = u[:, 6] < .5
    brightness, contrast = [(1 + .06 * (2 * u[:, i] - 1))[:, None, None, None]
                            for i in (7, 8)]
    gain = torch.where(u[:, 9:10] < .3, 1 + .02 * (2 * u[:, 10:13] - 1), 1.)
    region = mask[:, None]
    center = (warped * region).sum((-2, -1), keepdim=True) / region.sum(
        (-2, -1), keepdim=True).clamp_min(1)
    adjusted = torch.where(photometric[:, None, None, None],
                           ((warped - center) * contrast + center) * brightness, warped)
    result = torch.where(region, (adjusted * gain[:, :, None, None]).clamp(0, 1), warped)
    return result.contiguous(memory_format=torch.channels_last), mask, dict(
        flip=flip, affine_requested=use_affine, affine_accepted=accepted,
        retained=torch.where(accepted, retained, 1.), photo=photometric, gain=u[:, 9] < .3)
