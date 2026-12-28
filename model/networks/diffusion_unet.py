"""
diffusion_unet.py
─────────────────
The denoiser and the sampler for the bidirectional diffusion model (exp10).

ONE NETWORK, BOTH DIRECTIONS. The denoiser is told which way it is translating
through a learned direction embedding added to the time embedding, so MRI->CT and
CT->MRI share every convolution. With 32 training patients, sharing is worth more
than two specialised networks would be.

THE PARAMETERISATION. Time t runs over [0, 1] with

    x_t = cos(pi t / 2) * x0  +  sin(pi t / 2) * noise
    v   = cos(pi t / 2) * noise  -  sin(pi t / 2) * x0

and the network predicts v. At t = 1 the image is EXACTLY noise and v = -x0, so
sampling starts from a state the network was trained on. Schedules that stop just
short of pure noise leak the target's mean brightness during training and then get
it wrong at sampling, which here would be a systematic HU offset.

WHY PIXELS AND NOT A LATENT SPACE. Latent diffusion is cheaper, but its decoder
sets a ceiling on sharpness, and the usual decoders are trained on photographs.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

MRI_TO_CT, CT_TO_MRI = 0, 1


def alpha_sigma(t):
    """Signal and noise weights at time t (shape [B]), broadcastable to images."""
    angle = t.view(-1, 1, 1, 1) * math.pi / 2
    return torch.cos(angle), torch.sin(angle)


def _group_norm(channels):
    groups = next(g for g in (32, 16, 8, 4, 2, 1) if channels % g == 0)
    return nn.GroupNorm(groups, channels)


def _zero(module):
    """Zero-initialise, so each residual branch starts as the identity."""
    nn.init.zeros_(module.weight)
    nn.init.zeros_(module.bias)
    return module


class ResBlock(nn.Module):
    """Residual block whose second normalisation is scaled and shifted by emb."""

    def __init__(self, c_in, c_out, emb_dim, dropout):
        super().__init__()
        self.norm1, self.conv1 = _group_norm(c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * c_out)
        self.norm2, self.drop = _group_norm(c_out), nn.Dropout(dropout)
        self.conv2 = _zero(nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(self.drop(F.silu(h)))


class SelfAttention(nn.Module):
    """Global self-attention. Used only at the coarsest resolution."""

    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.norm = _group_norm(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.out = _zero(nn.Conv2d(channels, channels, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = (self.qkv(self.norm(x))
                   .reshape(b, 3, self.heads, c // self.heads, h * w)
                   .transpose(-1, -2).unbind(1))
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(y.transpose(-1, -2).reshape(b, c, h, w))


class DiffusionUNet(nn.Module):
    """
    forward(x_t, source, t, direction) -> predicted v

    x_t        noisy target image, [B,1,H,W]
    source     clean source image, concatenated on the channel axis
    t          [B] in [0,1]
    direction  [B] of MRI_TO_CT / CT_TO_MRI
    """

    def __init__(self, in_channels=1, out_channels=1, ngf=64, num_downs=4,
                 channel_max=256, n_blocks=2, heads=4, dropout=0.1):
        super().__init__()
        self.ngf = ngf
        emb_dim = 4 * ngf
        self.time_mlp = nn.Sequential(nn.Linear(ngf, emb_dim), nn.SiLU(),
                                      nn.Linear(emb_dim, emb_dim))
        self.direction = nn.Embedding(2, emb_dim)

        chans = [min(ngf * 2 ** i, channel_max) for i in range(num_downs + 1)]
        self.conv_in = nn.Conv2d(in_channels + out_channels, ngf, 3, padding=1)

        c, skips = ngf, [ngf]
        self.down = nn.ModuleList()
        for level, c_out in enumerate(chans):
            blocks = nn.ModuleList()
            for _ in range(n_blocks):
                blocks.append(ResBlock(c, c_out, emb_dim, dropout))
                c = c_out
                skips.append(c)
            last = level == num_downs
            self.down.append(nn.ModuleDict({
                "blocks": blocks,
                "resample": (nn.Identity() if last
                             else nn.Conv2d(c, c, 3, stride=2, padding=1))}))
            if not last:
                skips.append(c)

        self.mid1 = ResBlock(c, c, emb_dim, dropout)
        self.attn = SelfAttention(c, heads)
        self.mid2 = ResBlock(c, c, emb_dim, dropout)

        self.up = nn.ModuleList()
        for level, c_out in reversed(list(enumerate(chans))):
            blocks = nn.ModuleList()
            for _ in range(n_blocks + 1):
                blocks.append(ResBlock(c + skips.pop(), c_out, emb_dim, dropout))
                c = c_out
            self.up.append(nn.ModuleDict({
                "blocks": blocks,
                "resample": (nn.Identity() if level == 0 else nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c, c, 3, padding=1)))}))

        self.norm_out = _group_norm(c)
        self.conv_out = _zero(nn.Conv2d(c, out_channels, 3, padding=1))

        logger.info("DiffusionUNet: channels=%s n_blocks=%d params=%.1fM",
                    chans, n_blocks, sum(p.numel() for p in self.parameters()) / 1e6)

    def _embed(self, t, direction):
        half = self.ngf // 2
        freqs = torch.exp(-math.log(10000.0) / half
                          * torch.arange(half, device=t.device, dtype=torch.float32))
        args = 1000.0 * t.float()[:, None] * freqs[None]
        return (self.time_mlp(torch.cat([args.cos(), args.sin()], dim=1))
                + self.direction(direction))

    def forward(self, x_t, source, t, direction):
        emb = self._embed(t, direction)
        h = self.conv_in(torch.cat([x_t, source], dim=1))
        skips = [h]
        for i, level in enumerate(self.down):
            for block in level["blocks"]:
                h = block(h, emb)
                skips.append(h)
            if i < len(self.down) - 1:
                h = level["resample"](h)
                skips.append(h)

        h = self.mid2(self.attn(self.mid1(h, emb)), emb)

        for level in self.up:
            for block in level["blocks"]:
                h = block(torch.cat([h, skips.pop()], dim=1), emb)
            h = level["resample"](h)
        return self.conv_out(F.silu(self.norm_out(h)))


class DiffusionSampler(nn.Module):
    """
    One direction of the denoiser, wrapped to look like an ordinary generator:
    source image in, translated image out.

    Deterministic DDIM. The starting noise comes from a private generator with a
    fixed seed, so the same slice always gives the same image, and validating does
    not disturb the training RNG stream. A different seed gives a different
    plausible image; where two seeds disagree, the detail is invented.
    """

    def __init__(self, net, direction, steps=25, seed=1337):
        super().__init__()
        self.net, self.direction = net, int(direction)
        self.steps, self.seed = int(steps), int(seed)

    @torch.no_grad()
    def forward(self, source):
        b = source.size(0)
        # Drawn on the CPU so the noise is the same on every device.
        rng = torch.Generator().manual_seed(self.seed)
        x = torch.randn((1,) + tuple(source.shape[1:]), generator=rng)
        x = x.to(source.device).expand(b, -1, -1, -1)
        direction = torch.full((b,), self.direction, dtype=torch.long,
                               device=source.device)

        times = torch.linspace(1.0, 0.0, self.steps + 1, device=source.device)
        for now, following in zip(times[:-1], times[1:]):
            t = now.expand(b)
            alpha, sigma = alpha_sigma(t)
            v = self.net(x, source, t, direction).float()
            x0 = (alpha * x - sigma * v).clamp(-1.0, 1.0)
            # Recomputed from the clamped x0, so image and noise stay consistent.
            noise = (x - alpha * x0) / sigma
            alpha, sigma = alpha_sigma(following.expand(b))
            x = alpha * x0 + sigma * noise
        return x0


def build_diffusion_unet(cfg_generator):
    """Construct the denoiser described by cfg.model.generator."""
    return DiffusionUNet(
        in_channels=cfg_generator.get("in_channels", 1),
        out_channels=cfg_generator.get("out_channels", 1),
        ngf=cfg_generator.get("ngf", 64),
        num_downs=cfg_generator.get("num_downs", 4),
        channel_max=cfg_generator.get("channel_max", 256),
        n_blocks=cfg_generator.get("n_blocks", 2),
        heads=cfg_generator.get("attn_heads", 4),
        dropout=cfg_generator.get("dropout_p", 0.1),
    )
