"""
pix2pixhd.py
────────────
The three losses pix2pixHD adds to, or changes in, a conditional GAN.

  MultiscaleGANLoss     the ordinary GAN loss, summed over discriminator scales
  FeatureMatchingLoss   L1 between D's hidden activations on real and fake CT
  VGGPerceptualLoss     L1 between ImageNet VGG19 activations of real and fake CT

NEITHER RECONSTRUCTION TERM MEASURES HOUNSFIELD UNITS. Both compare features,
so absolute intensity is only constrained indirectly. That is the published
objective. If exp9 gets edges right and HU wrong, add loss.lambda_l1.
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class MultiscaleGANLoss(nn.Module):
    """
    Adapts a GANLoss to a discriminator that returns one score map per scale.

    Losses are SUMMED over scales, the reference convention. Statistics are
    averaged, so D_acc_real and D_acc_fake stay fractions and stay comparable
    with the single-scale runs.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base

    def d_loss(self, preds_real, preds_fake):
        results = [self.base.d_loss(r, f) for r, f in zip(preds_real, preds_fake)]
        stats = {key: torch.stack([s[key] for _, s in results]).mean()
                 for key in results[0][1]}
        return sum(loss for loss, _ in results), stats

    def g_loss(self, preds_fake):
        return sum(self.base.g_loss(p) for p in preds_fake)


class FeatureMatchingLoss(nn.Module):
    """
    Match the discriminator's hidden activations, real against fake.

    A steadier signal than the adversarial score: it says which features differ
    rather than only whether D was fooled. Real activations are targets, so they
    are detached. Weighting follows the reference: 4/(n_layers+1) per activation,
    averaged over scales. The last entry per scale is the score map, which the GAN
    loss already uses, so it is skipped.
    """

    def forward(self, feats_real, feats_fake):
        total = 0.0
        for real, fake in zip(feats_real, feats_fake):
            weight = 4.0 / (len(fake) - 1)
            for r, f in zip(real[:-1], fake[:-1]):
                total = total + weight * F.l1_loss(f.float(), r.detach().float())
        return total / len(feats_fake)


class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss on VGG19 relu1_1 .. relu5_1, weighted 1/32 .. 1.

    ONE DEPARTURE FROM THE REFERENCE. It feeds [-1,1] images to VGG directly; here
    they are mapped to [0,1] and given the ImageNet mean and std the weights were
    trained with.

    `pretrained=False` gives random weights. It exists so the smoke test does not
    download 550 MB, and it is not a meaningful loss for a real run.
    """

    TAPS = {1: 1 / 32, 6: 1 / 16, 11: 1 / 8, 20: 1 / 4, 29: 1.0}

    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        if pretrained:
            try:
                net = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
            except Exception as exc:
                raise RuntimeError(
                    "Could not load the ImageNet VGG19 weights (~550 MB, "
                    "downloaded once). On Kaggle, turn Internet on in the "
                    "notebook settings. To train without this term, use "
                    "--set loss.lambda_vgg=0."
                ) from exc
        else:
            logger.warning("VGG perceptual loss is using RANDOM weights "
                           "(loss.vgg_pretrained: false). For smoke tests only.")
            net = vgg19(weights=None)

        self.features = net.features[:max(self.TAPS) + 1].eval()
        self.features.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _activations(self, x):
        x = ((x + 1.0) / 2.0).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.TAPS:
                out.append(x)
        return out

    def forward(self, fake, real, mask):
        # Outside the mask is padding. Putting the real pixels there makes the
        # two inputs identical, so padding adds no error of its own.
        fake = fake * mask + real * (1.0 - mask)
        with torch.no_grad():
            targets = self._activations(real)
        return sum(w * F.l1_loss(f.float(), r.float())
                   for w, f, r in zip(self.TAPS.values(), self._activations(fake),
                                      targets))
