"""
pix2pixhd.py
────────────
The two networks of pix2pixHD (Wang et al., CVPR 2018): the global ResNet
generator and the multi-scale PatchGAN discriminator.

THE GENERATOR HAS NO SKIP CONNECTIONS. The U-Net in unet.py copies encoder
activations straight across to the decoder, which makes it easy to carry MRI
edges, and MRI texture, into the CT. Here everything passes through a 1/16
resolution stack of residual blocks, so the image has to be re-synthesised
rather than recoloured. That is the architectural question exp9 asks.

WHAT IS LEFT OUT. The paper's "local enhancer" is a second, outer generator that
takes a trained global generator from 1024 px to 2048 px. Slices here are at most
430 px and train as 256 px crops, so there is no higher resolution to enhance to.
The reference code also defaults to the global generator alone (--netG global).
Instance maps and the feature encoder need segmentation labels, which this
dataset does not have.
"""

import logging

import torch.nn as nn

from .init import get_norm_layer, init_weights, uses_bias
from .patchgan import NLayerDiscriminator

logger = logging.getLogger(__name__)


class ResnetBlock(nn.Module):
    """x + F(x), two 3x3 convolutions, reflection-padded."""

    def __init__(self, channels, norm_layer, bias):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=bias),
            norm_layer(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=bias),
            norm_layer(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class GlobalGenerator(nn.Module):
    """
    7x7 conv -> num_downs strided convs -> n_blocks residual blocks ->
    num_downs transposed convs -> 7x7 conv -> tanh.

    Fully convolutional: any input whose sides divide by 2**num_downs works, which
    is what lets validation run on whole padded slices.
    """

    def __init__(self, in_channels=1, out_channels=1, ngf=32, num_downs=4,
                 n_blocks=9, norm="instance"):
        super().__init__()
        norm_layer = get_norm_layer(norm)
        bias = uses_bias(norm)

        layers = [nn.ReflectionPad2d(3),
                  nn.Conv2d(in_channels, ngf, kernel_size=7, bias=bias),
                  norm_layer(ngf), nn.ReLU(inplace=True)]

        for i in range(num_downs):
            c = ngf * 2 ** i
            layers += [nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1,
                                 bias=bias),
                       norm_layer(c * 2), nn.ReLU(inplace=True)]

        layers += [ResnetBlock(ngf * 2 ** num_downs, norm_layer, bias)
                   for _ in range(n_blocks)]

        for i in reversed(range(num_downs)):
            c = ngf * 2 ** i
            layers += [nn.ConvTranspose2d(c * 2, c, kernel_size=3, stride=2,
                                          padding=1, output_padding=1, bias=bias),
                       norm_layer(c), nn.ReLU(inplace=True)]

        layers += [nn.ReflectionPad2d(3),
                   nn.Conv2d(ngf, out_channels, kernel_size=7), nn.Tanh()]

        self.model = nn.Sequential(*layers)
        init_weights(self)
        logger.info("GlobalGenerator: num_downs=%d ngf=%d n_blocks=%d params=%.1fM",
                    num_downs, ngf, n_blocks,
                    sum(p.numel() for p in self.parameters()) / 1e6)

    def forward(self, x):
        return self.model(x)


class MultiscaleDiscriminator(nn.Module):
    """
    num_scales identical PatchGANs, each seeing the image at half the previous
    resolution.

    One 70x70 PatchGAN judges local texture only. The same network on a 2x
    downsampled image covers 140 mm, so the coarser critic can object to anatomy
    that is locally plausible and globally wrong, without a deeper network.

    forward() returns a LIST of score maps, finest first. Its losses therefore
    need losses/pix2pixhd.MultiscaleGANLoss, which build_losses selects.
    """

    def __init__(self, in_channels=2, ndf=64, n_layers=3, num_scales=2,
                 norm="instance", spectral=True):
        super().__init__()
        self.scales = nn.ModuleList(
            NLayerDiscriminator(in_channels, ndf, n_layers, norm, spectral)
            for _ in range(num_scales))
        self.downsample = nn.AvgPool2d(3, stride=2, padding=1,
                                       count_include_pad=False)

    def features(self, x):
        """
        Per scale: every hidden activation, then the score map last.

        Feature matching needs the hidden activations; forward() needs only the
        scores. Taps sit after each LeakyReLU, as in the reference code.
        """
        out = []
        for i, net in enumerate(self.scales):
            if i:
                x = self.downsample(x)
            h, taps = x, []
            for layer in net.model:
                h = layer(h)
                if isinstance(layer, nn.LeakyReLU):
                    taps.append(h)
            out.append(taps + [h])
        return out

    def forward(self, x):
        return [taps[-1] for taps in self.features(x)]


def build_global_generator(cfg_generator):
    """Construct the generator described by cfg.model.generator."""
    return GlobalGenerator(
        in_channels=cfg_generator.get("in_channels", 1),
        out_channels=cfg_generator.get("out_channels", 1),
        ngf=cfg_generator.get("ngf", 32),
        num_downs=cfg_generator.get("num_downs", 4),
        n_blocks=cfg_generator.get("n_blocks", 9),
        norm=cfg_generator.get("norm", "instance"),
    )


def build_multiscale_discriminator(cfg_model, spectral):
    """Construct the discriminator described by cfg.model.discriminator."""
    disc, gen = cfg_model.discriminator, cfg_model.generator
    in_channels = gen.get("out_channels", 1)
    if disc.get("conditional", True):
        in_channels += gen.get("in_channels", 1)
    return MultiscaleDiscriminator(
        in_channels=in_channels,
        ndf=disc.get("ndf", 64),
        n_layers=disc.get("n_layers", 3),
        num_scales=disc.get("num_scales", 2),
        norm=gen.get("norm", "instance"),
        spectral=bool(spectral),
    )
