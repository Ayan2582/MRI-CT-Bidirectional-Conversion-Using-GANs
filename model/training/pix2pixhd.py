"""
pix2pixhd.py
────────────
pix2pixHD: a ResNet generator, a multi-scale discriminator, and two feature
losses in place of pixel L1.

    L_total = lambda_gan  * sum_k L_GAN(D_k)
            + lambda_feat * L_feature_matching(D)
            + lambda_vgg  * L_VGG(G(A), B)

WHAT IT INHERITS. The whole optimisation step. The networks come from
networks/builder.py, the multi-scale GAN loss from losses/builder.py, and this
class adds only the two feature losses, through extra_G_terms. backward_D and
backward_G are not overridden.
"""

import logging

import torch

from .pix2pix_nce import Pix2PixNCEModel

logger = logging.getLogger(__name__)


class Pix2PixHDModel(Pix2PixNCEModel):

    def __init__(self, cfg, device):
        # Checked before super(): each would otherwise fail deep inside a step
        # with an error that does not name the setting responsible.
        if float(cfg.get_path("loss.lambda_nce", 0.0)) > 0:
            raise ValueError(
                "model.name 'pix2pixhd' does not support loss.lambda_nce > 0: "
                "PatchNCE reads encoder taps that only the U-Net and StyleGAN2 "
                "generators expose. Set loss.lambda_nce: 0.")
        if cfg.get_path("stabilizers.r1.enabled", False):
            raise ValueError(
                "model.name 'pix2pixhd' does not support stabilizers.r1: the "
                "penalty expects one score map and the multi-scale "
                "discriminator returns several. Set stabilizers.r1.enabled: false.")
        disc_type = cfg.get_path("model.discriminator.type", "patchgan")
        if disc_type != "multiscale":
            raise ValueError(
                "model.name 'pix2pixhd' needs model.discriminator.type: "
                f"multiscale, got '{disc_type}'.")

        super().__init__(cfg, device)
        # A frozen loss network, not a trained one: it lives in self.criteria, so
        # it is in no optimizer and no checkpoint.
        if self.plan.use_vgg:
            self.criteria["vgg"].to(device)

    def _paired_augment(self, a, b):
        """
        DiffAugment two batches with the SAME random parameters.

        The adversarial loss wants independent draws. Feature matching compares
        activations position by position, so there a different shift or cutout on
        each side would be scored as an error the generator did not make. The seed
        comes from the global RNG, so a resumed run draws the same sequence.
        """
        if not self.diffaug.enabled:
            return a, b
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,)))
        devices = [a.device] if a.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            a = self.diffaug(a)
            torch.manual_seed(seed)
            b = self.diffaug(b)
        return a, b

    def extra_G_terms(self, stats):
        loss = super().extra_G_terms(stats)

        # backward_G logs G_GAN only once the adversary is active. During GAN
        # warm-up D is untrained and its features mean nothing.
        if self.plan.use_feat and "G_GAN" in stats:
            real_in, fake_in = self._paired_augment(
                self._d_input(self.real_A, self.real_B),
                self._d_input(self.real_A, self.fake_B))
            with torch.no_grad():
                feats_real = self.netD.features(real_in)
            g_feat = self.criteria["feat"](feats_real, self.netD.features(fake_in))
            loss = loss + self.plan.lambda_feat * g_feat
            stats["G_feat"] = g_feat.detach()

        if self.plan.use_vgg:
            g_vgg = self.criteria["vgg"](self.fake_B, self.real_B, self.mask)
            loss = loss + self.plan.lambda_vgg * g_vgg
            stats["G_VGG"] = g_vgg.detach()

        return loss

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        state["loss_plan"]["lambda_feat"] = self.plan.lambda_feat
        state["loss_plan"]["lambda_vgg"] = self.plan.lambda_vgg
        return state
