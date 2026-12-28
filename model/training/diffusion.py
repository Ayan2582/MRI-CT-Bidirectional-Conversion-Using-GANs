"""
diffusion.py
────────────
Bidirectional conditional diffusion: MRI -> CT and CT -> MRI in one network.

Every step trains both directions on the same pairs. There is no discriminator:
sharpness comes from sampling the distribution of plausible targets rather than
predicting its average, which is what L1 does and why L1 blurs.

WHAT IT INHERITS. Construction, EMA and the checkpoint contract, from
Pix2PixNCEModel. The step itself is replaced, because there is no adversary and
the generator is never run end to end during training.
"""

import logging

import torch
import torch.nn as nn

from ..networks.diffusion_unet import (CT_TO_MRI, MRI_TO_CT, DiffusionSampler,
                                       alpha_sigma)
from .pix2pix_nce import Pix2PixNCEModel

logger = logging.getLogger(__name__)


class DiffusionModel(Pix2PixNCEModel):

    def __init__(self, cfg, device):
        gen_type = cfg.get_path("model.generator.type", "unet")
        if gen_type != "diffusion_unet":
            raise ValueError("model.name 'diffusion' needs model.generator.type: "
                             f"diffusion_unet, got '{gen_type}'.")
        super().__init__(cfg, device)
        self.sample_steps = int(cfg.get_path("model.generator.sample_steps", 25))
        self.sample_seed = int(cfg.get_path("model.generator.sample_seed", 1337))

    def _loss(self):
        """Mean squared error on v, both directions in one batch."""
        source = torch.cat([self.real_A, self.real_B])
        target = torch.cat([self.real_B, self.real_A])
        n = self.real_A.size(0)
        direction = torch.tensor([MRI_TO_CT] * n + [CT_TO_MRI] * n,
                                 device=self.device)

        t = torch.rand(2 * n, device=self.device)
        noise = torch.randn_like(target)
        alpha, sigma = alpha_sigma(t)
        v = alpha * noise - sigma * target
        pred = self.netG(alpha * target + sigma * noise, source, t, direction)

        # NOT masked, unlike every other loss here. The sampler starts with noise
        # in the padding too, so the network has to learn to clear it.
        per_sample = (pred.float() - v).pow(2).flatten(1).mean(1)
        return per_sample[:n].mean(), per_sample[n:].mean()

    def optimize_parameters(self, batch, epoch, scaler, amp_ctx):
        self.set_input(batch)
        with amp_ctx:
            to_ct, to_mri = self._loss()
            loss = self.plan.lambda_diffusion * 0.5 * (to_ct + to_mri)

        self.optimizer_G.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if self.grad_clip > 0:
            scaler.unscale_(self.optimizer_G)
            nn.utils.clip_grad_norm_(self.netG.parameters(), self.grad_clip)
        scaler.step(self.optimizer_G)
        scaler.update()

        if self.ema is not None:
            self.ema.update(self.netG, epoch)
        self.global_step += 1
        return {"G_total": float(loss.detach()),
                "G_diff_mr2ct": float(to_ct.detach()),
                "G_diff_ct2mr": float(to_mri.detach())}

    # ── Evaluation ───────────────────────────────────────────────────────────

    def _sampler(self, direction):
        return DiffusionSampler(super().generator_for_eval(), direction,
                                self.sample_steps, self.sample_seed)

    def generator_for_eval(self):
        return self._sampler(MRI_TO_CT)

    def reverse_generator_for_eval(self):
        return self._sampler(CT_TO_MRI)

    def set_eval_mode(self, net):
        return net.eval()

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        state["loss_plan"]["lambda_diffusion"] = self.plan.lambda_diffusion
        return state
