"""
Purpose: StepJEPA graph: one SMDM GPT serves encoder, predictor, decoder, and readout.
Inputs: Config, arm, optional pretrained SMDM weights.
Outputs: Latent slots, halt scores, decoded steps, and answers.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.backbone import SMDMBackbone
from model.decoder import Decoder
from model.encoder import Encoder
from model.modules import StepJEPAModules, cached_arange, causal_mask, pad_key_mask
from model.predictor import Predictor
from model.readout import Readout
from training.losses import (
    canvas_ce,
    canvas_ce_rows,
    halt_loss,
    jepa_loss_batch,
    lambda_j_at,
    next_token_targets,
    sigreg_loss,
    token_ce,
)
from training.schedule import p_ro_at


class StepJEPA(nn.Module):
    def __init__(self, cfg, arm="A", load_pretrained=False, root=None):
        super().__init__()
        if arm not in ("A", "B"):
            raise ValueError("StepJEPA arms are A and B")
        self.cfg = cfg
        self.arm = arm
        self.backbone = SMDMBackbone(cfg, load_pretrained=load_pretrained, root=root)
        self.heads = StepJEPAModules(cfg)
        self.encoder = Encoder(self.backbone, self.heads)
        self.predictor = Predictor(self.backbone, self.heads, cfg["stepjepa"]["M"])
        self.decoder = Decoder(self.backbone, self.heads)
        self.readout = Readout(self.backbone, self.heads)
        self.K = cfg["stepjepa"]["K"]
        self.J = cfg["stepjepa"]["J"]
        self.S_ro = cfg["stepjepa"]["S_ro"]
        runtime = cfg.get("runtime") or {}
        self.backbone.set_activation_checkpoint(
            bool(runtime.get("activation_checkpoint", True))
        )
        # Skip padded predictor rows. Fallback keeps the original full-batch loop.
        # Dropout-on RNG differs because padded forwards no longer consume LoRA dropout.
        self.skip_padded_predictor = bool(runtime.get("skip_padded_predictor", True))
        self.encode_valid_steps = bool(runtime.get("encode_valid_steps", True))

    def sample_delta(self, batch, device):
        return torch.randint(0, self.J + 1, (batch,), device=device)

    def resolve_delta(self, batch, device, delta=None, eval_delta0=False):
        if eval_delta0:
            return torch.zeros(batch, device=device, dtype=torch.long)
        if delta is None:
            return self.sample_delta(batch, device)
        if not torch.is_tensor(delta):
            delta = torch.full((batch,), int(delta), device=device, dtype=torch.long)
        return delta.to(device=device, dtype=torch.long).reshape(-1)

    def encode_steps(self, s0_ids, s0_mask, step_ids, step_mask, trace_length):
        """Gold latents [B, T+1, K, d]. Index 0 is z0. Padded empty canvases are not gold."""
        batch, max_t, length = step_ids.shape
        if not self.encode_valid_steps:
            ids = torch.cat([s0_ids.unsqueeze(1), step_ids], dim=1)
            masks = torch.cat([s0_mask.unsqueeze(1), step_mask], dim=1)
            flat_z = self.encoder.forward(
                ids.reshape(batch * (max_t + 1), length),
                masks.reshape(batch * (max_t + 1), length),
            )
            gold = flat_z.view(batch, max_t + 1, self.K, -1)
            step_idx = torch.arange(max_t, device=gold.device).view(1, max_t)
            valid = (step_idx < trace_length.view(batch, 1)).to(dtype=gold.dtype)
            gold = gold.clone()
            gold[:, 1:] = gold[:, 1:] * valid[:, :, None, None]
            return gold
        z0 = self.encoder.forward(s0_ids, s0_mask)
        gold = z0.new_zeros(batch, max_t + 1, self.K, z0.shape[-1])
        gold[:, 0] = z0
        if max_t == 0:
            return gold
        step_idx = torch.arange(max_t, device=step_ids.device).view(1, max_t)
        valid = step_idx < trace_length.view(batch, 1)
        flat_valid = valid.reshape(-1)
        idx = flat_valid.nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            return gold
        flat_ids = step_ids.reshape(batch * max_t, length)
        flat_mask = step_mask.reshape(batch * max_t, length)
        zt = self.encoder.forward(
            flat_ids.index_select(0, idx),
            flat_mask.index_select(0, idx),
        )
        packed = gold.new_zeros(batch * max_t, self.K, z0.shape[-1])
        packed = packed.index_copy(0, idx, zt)
        gold[:, 1:] = packed.view(batch, max_t, self.K, -1)
        return gold

    def _rollout_steps(self, trace_length, step_ids):
        return int(step_ids.shape[1]) if step_ids.shape[1] else int(trace_length.max())

    def _predict_step(self, x_ids, x_mask, context, delta, trace_length, t):
        """Run the predictor on rows with a remaining gold transition at step t."""
        if (not self.skip_padded_predictor) or trace_length is None:
            return self.predictor.forward_step(x_ids, x_mask, context, delta)
        active = trace_length >= t
        idx = active.nonzero(as_tuple=False).view(-1)
        batch = x_ids.shape[0]
        if idx.numel() == batch:
            return self.predictor.forward_step(x_ids, x_mask, context, delta)
        z_hat = context.new_zeros(batch, self.K, context.shape[-1])
        p_done = context.new_zeros(batch)
        if idx.numel() == 0:
            return z_hat, p_done
        z_sub, p_sub = self.predictor.forward_step(
            x_ids.index_select(0, idx),
            x_mask.index_select(0, idx),
            context.index_select(0, idx),
            delta.index_select(0, idx),
        )
        z_hat = z_hat.index_copy(0, idx, z_sub)
        p_done = p_done.index_copy(0, idx, p_sub)
        return z_hat, p_done

    def teacher_forced(self, x_ids, x_mask, gold, delta, trace_length):
        preds = []
        dones = []
        steps = int(gold.shape[1] - 1)
        for t in range(1, steps + 1):
            z_hat, p_done = self._predict_step(
                x_ids, x_mask, gold[:, :t], delta, trace_length, t
            )
            preds.append(z_hat)
            dones.append(p_done)
        return torch.stack(preds, dim=1), torch.stack(dones, dim=1)

    def rollout(self, x_ids, x_mask, z0, steps, delta):
        context = z0.unsqueeze(1)
        preds = []
        dones = []
        for _ in range(steps):
            z_hat, p_done = self.predictor.forward_step(
                x_ids, x_mask, context, delta
            )
            preds.append(z_hat)
            dones.append(p_done)
            context = torch.cat([context, z_hat.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1), torch.stack(dones, dim=1)

    def rollout_from_prev(self, x_ids, x_mask, z0, prev, steps, delta, trace_length=None):
        """Condition on gold z0 plus the previous rollout. z0 stays gold."""
        preds = []
        dones = []
        for t in range(1, steps + 1):
            context = torch.cat([z0.unsqueeze(1), prev[:, : t - 1]], dim=1)
            z_hat, p_done = self._predict_step(
                x_ids, x_mask, context, delta, trace_length, t
            )
            preds.append(z_hat)
            dones.append(p_done)
        return torch.stack(preds, dim=1), torch.stack(dones, dim=1)

    def training_rollouts(self, x_ids, x_mask, gold, z0, delta, trace_length):
        """Pass 1 teacher-forced. Later passes condition on the previous outer pass.

        Pass s sees gold z0 plus ŷ_{1:T-1} from pass s-1. It does not unroll
        its own same-pass predictions. z0 stays gold. End-to-end grads remain.
        """
        tf_pred, tf_done = self.teacher_forced(
            x_ids, x_mask, gold, delta, trace_length
        )
        steps = int(gold.shape[1] - 1)
        preds = [tf_pred]
        dones = [tf_done]
        prev = tf_pred
        for _s in range(2, int(self.S_ro) + 1):
            pred, done = self.rollout_from_prev(
                x_ids, x_mask, z0, prev, steps, delta, trace_length
            )
            preds.append(pred)
            dones.append(done)
            prev = pred
        return preds, dones

    def decode_all(
        self,
        gold_or_pred,
        step_ids,
        step_mask,
        s0_ids,
        s0_mask,
        delta,
        include_s0,
        trace_length,
    ):
        losses = []
        batch = step_ids.shape[0]
        if include_s0:
            logits = self.decoder.forward(gold_or_pred[:, 0], s0_ids, s0_mask, delta)
            losses.append(canvas_ce(logits, s0_ids))
        steps = step_ids.shape[1]
        if steps == 0:
            return torch.stack(losses).mean()
        slots = gold_or_pred[:, 1 : steps + 1] if include_s0 else gold_or_pred[:, :steps]
        flat_slots = slots.reshape(batch * steps, slots.shape[2], slots.shape[3])
        flat_ids = step_ids.reshape(batch * steps, step_ids.shape[2])
        flat_mask = step_mask.reshape(batch * steps, step_mask.shape[2])
        flat_delta = delta.view(batch, 1).expand(batch, steps).reshape(batch * steps)
        logits = self.decoder.forward(flat_slots, flat_ids, flat_mask, flat_delta)
        per = canvas_ce_rows(logits, flat_ids).view(batch, steps)
        t_idx = torch.arange(steps, device=step_ids.device).view(1, steps)
        valid = t_idx < trace_length.view(batch, 1)
        valid_f = valid.to(dtype=per.dtype)
        counts = valid_f.sum(dim=0)
        present = (counts > 0).to(dtype=per.dtype)
        per_t = (per * valid_f).sum(dim=0) / counts.clamp_min(1)
        if include_s0:
            terms = torch.cat([losses[0].reshape(1), per_t])
            weights = torch.cat([per.new_ones(1), present])
        else:
            terms = per_t
            weights = present
        return (terms * weights).sum() / weights.sum().clamp_min(1)

    def answer_ce(self, x_ids, x_mask, chain, answer_ids, answer_mask, delta, trace_length):
        """Readout [x; z_1:T] -> y. T is per-example trace_length, not padded width."""
        logits = self.readout.forward(
            x_ids,
            x_mask,
            chain,
            answer_ids,
            answer_mask,
            delta,
            p_drop=self.cfg["losses"]["p_drop"],
            drop_prompt=self.training,
            trace_length=trace_length,
        )
        return canvas_ce(logits, answer_ids)

    def cot_loss(self, x_ids, x_mask, cot_ids, cot_mask):
        """Pack unpadded x then CoT so positions follow per-example |x|, not pad width."""
        pad = self.backbone.pad_id
        x_lens = x_mask.long().sum(dim=-1)
        c_lens = cot_mask.long().sum(dim=-1)
        max_len = int((x_lens + c_lens).max())
        batch = x_ids.shape[0]
        n_x = x_ids.shape[1]
        n_c = cot_ids.shape[1]
        ids = x_ids.new_full((batch, max_len), pad)
        keep = x_ids.new_zeros((batch, max_len))
        x_width = min(n_x, max_len)
        x_keep = x_mask[:, :x_width].bool()
        ids[:, :x_width] = torch.where(x_keep, x_ids[:, :x_width], ids[:, :x_width])
        keep[:, :x_width] = x_mask[:, :x_width]
        dest = torch.arange(max_len, device=ids.device).unsqueeze(0)
        src = dest - x_lens.unsqueeze(1)
        cot_place = (src >= 0) & (src < c_lens.unsqueeze(1))
        if n_c:
            src_clamped = src.clamp(0, n_c - 1)
            ids = torch.where(cot_place, cot_ids.gather(1, src_clamped), ids)
            keep = torch.where(cot_place, torch.ones_like(keep), keep)
        embeds = self.backbone.embed_tokens(ids)
        _, length, _ = embeds.shape
        pos = cached_arange(length, ids.device).unsqueeze(0).expand(batch, -1)
        mask = causal_mask(length, ids.device, embeds.dtype)
        mask = mask.view(1, 1, length, length).expand(batch, 1, length, length)
        mask = pad_key_mask(mask, keep)
        hidden = self.backbone.forward_hidden(embeds, mask, pos)
        logits = self.backbone.logits(hidden[:, :-1])
        labels = next_token_targets(ids, keep, x_lens)
        return token_ce(logits, labels)

    def decode_texts(self, token_rows):
        texts = []
        eos = self.backbone.eos_id
        for row in token_rows:
            ids = [int(i) for i in row if int(i) != eos]
            texts.append(self.backbone.decode(ids).strip())
        return texts

    def decode_canvas(self, slots, canvas_ids, canvas_mask, delta):
        """Teacher-forced decoder argmax on a gold canvas. Used by reconstruction."""
        logits = self.decoder.forward(slots, canvas_ids, canvas_mask, delta)
        pred_ids = logits.argmax(dim=-1)
        texts = []
        eos = self.backbone.eos_id
        for b in range(canvas_ids.shape[0]):
            keep = canvas_mask[b].bool()
            ids = [int(i) for i in pred_ids[b][keep].tolist() if int(i) != eos]
            texts.append(self.backbone.decode(ids).strip())
        return texts

    def infer_answer(self, x_ids, x_mask, s0_ids, s0_mask):
        """Eval halt: learned p_done > tau, else T_max. Gold length is unused."""
        self.eval()
        device = x_ids.device
        delta = torch.zeros(x_ids.shape[0], device=device, dtype=torch.long)
        z0 = self.encoder.forward(s0_ids, s0_mask)
        t_max = int(self.cfg["evaluation"]["T_max"])
        context = z0.new_zeros(x_ids.shape[0], t_max + 1, self.K, z0.shape[-1])
        context[:, 0] = z0
        preds = []
        last_p_done = None
        tau = float(self.cfg["losses"]["tau"])
        stop_reason = "max_steps"
        for t in range(t_max):
            z_hat, p_done = self.predictor.forward_step(
                x_ids, x_mask, context[:, : t + 1], delta
            )
            preds.append(z_hat)
            context[:, t + 1] = z_hat
            last_p_done = float(p_done.reshape(-1)[0].detach().item())
            if last_p_done > tau:
                stop_reason = "learned_halt"
                break
        chain = torch.stack(preds, dim=1)
        halt_step = len(preds)
        # Readout length is the learned halt step, not a gold trace length.
        halt_length = torch.full(
            (x_ids.shape[0],), halt_step, device=device, dtype=torch.long
        )
        token_rows = self.greedy_answer(x_ids, x_mask, chain, delta, halt_length)
        texts = self.decode_texts(token_rows)
        return {
            "texts": texts,
            "token_rows": token_rows,
            "chain": chain,
            "halt_step": halt_step,
            "latent_steps": halt_step,
            "stop_reason": stop_reason,
            "p_done": last_p_done,
            "delta": delta,
        }

    def greedy_answer(self, x_ids, x_mask, chain, delta, trace_length):
        rows = []
        for b in range(x_ids.shape[0]):
            t_len = int(trace_length[b].item())
            generated = self.readout.greedy(
                x_ids[b : b + 1],
                x_mask[b : b + 1],
                chain[b : b + 1, :t_len],
                delta[b : b + 1],
                self.cfg["canvases"]["L_a"],
                self.backbone.eos_id,
                self.backbone.pad_id,
            )
            rows.append(generated[0])
        return rows

    def _pack_slots(self, tensor, keep_steps):
        """Pack [B, T, K, d] with keep_steps [B, T] in example-major order."""
        batch, steps, k, dim = tensor.shape
        keep = keep_steps.unsqueeze(-1).expand(batch, steps, k).reshape(-1)
        return tensor.reshape(-1, dim)[keep]

    def _sigreg_slots(self, gold, tf_pred, roll, trace_length):
        batch = gold.shape[0]
        t_gold = gold.shape[1]
        t_pred = tf_pred.shape[1]
        gold_idx = torch.arange(t_gold, device=gold.device).view(1, t_gold)
        pred_idx = torch.arange(t_pred, device=tf_pred.device).view(1, t_pred)
        gold_keep = gold_idx <= trace_length.view(batch, 1)
        pred_keep = pred_idx < trace_length.view(batch, 1)
        return (
            self._pack_slots(gold, gold_keep),
            self._pack_slots(tf_pred, pred_keep),
            self._pack_slots(roll, pred_keep),
        )

    def scheduled_sampling(self, x_ids, x_mask, gold, tf_pred, delta, p_ro, trace_length=None):
        """Detached mix of gold and predicted latents. Predictor still receives gradients."""
        batch = x_ids.shape[0]
        steps = gold.shape[1] - 1
        mixed = gold.detach().clone()
        replaced = 0
        total = 0
        for t in range(1, steps + 1):
            choose = torch.rand(batch, device=gold.device) < float(p_ro)
            pred = tf_pred[:, t - 1].detach()
            mixed[:, t] = torch.where(choose.view(batch, 1, 1), pred, gold[:, t].detach())
            replaced = replaced + choose.to(dtype=torch.float32).sum()
            total += batch
        preds = []
        dones = []
        for t in range(1, steps + 1):
            z_hat, p_done = self._predict_step(
                x_ids, x_mask, mixed[:, :t], delta, trace_length, t
            )
            preds.append(z_hat)
            dones.append(p_done)
        frac = 0.0 if total == 0 else replaced / float(total)
        return torch.stack(preds, dim=1), torch.stack(dones, dim=1), frac

    def forward_train(self, batch, step, total_steps, p_ro_override=None):
        x_ids, x_mask = batch["x_ids"], batch["x_mask"]
        s0_ids, s0_mask = batch["s0_ids"], batch["s0_mask"]
        step_ids, step_mask = batch["step_ids"], batch["step_mask"]
        answer_ids, answer_mask = batch["answer_ids"], batch["answer_mask"]
        cot_ids, cot_mask = batch["cot_ids"], batch["cot_mask"]
        trace_length = batch["trace_length"]
        device = x_ids.device
        delta = self.sample_delta(x_ids.shape[0], device)

        gold = self.encode_steps(s0_ids, s0_mask, step_ids, step_mask, trace_length)
        z0 = gold[:, 0]
        gold_steps = gold[:, 1:]

        roll_preds, roll_dones = self.training_rollouts(
            x_ids, x_mask, gold, z0, delta, trace_length
        )
        tf_pred, tf_done = roll_preds[0], roll_dones[0]
        roll_final, done_final = roll_preds[-1], roll_dones[-1]
        if not self.cfg["losses"]["pass_2_has_no_loss"]:
            raise RuntimeError("pass_2_has_no_loss=false is not wired in this MVP")
        if int(self.S_ro) != len(roll_preds):
            raise RuntimeError("training graph did not run S_ro rollouts")

        rec = self.decode_all(
            gold, step_ids, step_mask, s0_ids, s0_mask, delta, True, trace_length
        )
        gold_ans = self.answer_ce(
            x_ids, x_mask, gold_steps, answer_ids, answer_mask, delta, trace_length
        )
        jepa_src = roll_final if self.cfg["losses"]["jepa_on_pass_3_only"] else tf_pred
        done_src = done_final if self.cfg["losses"]["jepa_on_pass_3_only"] else tf_done
        pdec_src = roll_final if self.cfg["losses"]["jepa_on_pass_3_only"] else tf_pred
        ans_src = roll_final if self.cfg["losses"]["jepa_on_pass_3_only"] else tf_pred
        jepa = jepa_loss_batch(jepa_src, gold_steps, trace_length)
        pdec = self.decode_all(
            pdec_src, step_ids, step_mask, s0_ids, s0_mask, delta, False, trace_length
        )
        done = halt_loss(done_src, trace_length)
        pred_ans = self.answer_ce(
            x_ids, x_mask, ans_src, answer_ids, answer_mask, delta, trace_length
        )
        alpha_g = self.cfg["losses"]["alpha_g"]
        if self.cfg["losses"]["gold_rec_and_gold_ans_on_base_pass"]:
            ans = (1.0 - alpha_g) * pred_ans + alpha_g * gold_ans
        else:
            ans = pred_ans

        gold_slots, tf_slots, roll_slots = self._sigreg_slots(
            gold, tf_pred, roll_final, trace_length
        )
        sig_kwargs = {
            "n_dirs": self.cfg["losses"]["sigreg_D_u"],
            "n_grid": self.cfg["losses"]["sigreg_grid"],
            "interval": tuple(self.cfg["losses"]["sigreg_interval"]),
        }
        sig = sigreg_loss(gold_slots, **sig_kwargs) + sigreg_loss(tf_slots, **sig_kwargs)
        sig_n = 2.0
        if self.cfg["losses"]["sigreg_predicted"]:
            sig = sig + sigreg_loss(roll_slots, **sig_kwargs)
            sig_n = 3.0
        sig = sig / sig_n
        md_diag = self._md_diagnostics(
            jepa_src, gold_steps, gold_slots, tf_slots, roll_slots, trace_length, sig_kwargs
        )
        cot = self.cot_loss(x_ids, x_mask, cot_ids, cot_mask)

        lam = lambda_j_at(
            step,
            self.cfg["losses"]["lambda_j_peak"],
            self.cfg["losses"]["lambda_j_ramp_steps"],
            self.arm,
            self.cfg["losses"]["lambda_j_B"],
        )
        w_dec = self.cfg["losses"]["w_dec"]
        w_cot = self.cfg["losses"]["w_cot"]
        if p_ro_override is None:
            p_ro = p_ro_at(
                step,
                self.cfg["losses"]["p_ro"],
                int(total_steps) // 2,
            )
        else:
            p_ro = float(p_ro_override)
        ss_frac = 0.0
        ss_jepa = jepa.new_zeros(())
        ss_pdec = pdec.new_zeros(())
        ss_done_loss = done.new_zeros(())
        ss_ans = ans.new_zeros(())
        if p_ro > 0:
            ss_pred, ss_done, ss_frac = self.scheduled_sampling(
                x_ids, x_mask, gold, tf_pred, delta, p_ro, trace_length
            )
            ss_jepa = jepa_loss_batch(ss_pred, gold_steps, trace_length)
            ss_pdec = self.decode_all(
                ss_pred, step_ids, step_mask, s0_ids, s0_mask, delta, False, trace_length
            )
            ss_done_loss = halt_loss(ss_done, trace_length)
            ss_ans = self.answer_ce(
                x_ids, x_mask, ss_pred, answer_ids, answer_mask, delta, trace_length
            )
        total = (
            lam * (jepa + ss_jepa)
            + sig
            + w_dec * (rec + pdec + ss_pdec)
            + done
            + ss_done_loss
            + ans
            + ss_ans
            + w_cot * cot
        )
        return {
            "total": total,
            "jepa": jepa,
            "lambda_j": lam,
            "sigreg": sig,
            "rec": rec,
            "pdec": pdec,
            "done": done,
            "ans": ans,
            "cot": cot,
            "delta": delta,
            "gold": gold,
            "tf_pred": tf_pred,
            "roll3": roll_final,
            "n_rollouts": len(roll_preds),
            "m_passes": int(self.predictor.m_passes),
            "p_ro": p_ro,
            "p_ro_realized": ss_frac,
            **md_diag,
        }

    def _md_diagnostics(
        self, pred, gold_steps, gold_slots, tf_slots, roll_slots, trace_length, sig_kwargs
    ):
        """Half JEPA / SIGReg logs. Not added to total. Restores RNG after SIGReg."""
        if self.heads.md_fuse is None:
            return {}
        half = self.heads.md_fuse.half
        jepa_ell = jepa_loss_batch(pred[..., :half], gold_steps[..., :half], trace_length)
        jepa_L = jepa_loss_batch(pred[..., half:], gold_steps[..., half:], trace_length)
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

        def _mean_half(start, stop):
            parts = [
                sigreg_loss(gold_slots[:, start:stop], **sig_kwargs),
                sigreg_loss(tf_slots[:, start:stop], **sig_kwargs),
            ]
            if self.cfg["losses"]["sigreg_predicted"]:
                parts.append(sigreg_loss(roll_slots[:, start:stop], **sig_kwargs))
            return sum(parts) / float(len(parts))

        sigreg_ell = _mean_half(0, half)
        sigreg_L = _mean_half(half, 2 * half)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        return {
            "jepa_ell": jepa_ell,
            "jepa_L": jepa_L,
            "sigreg_ell": sigreg_ell,
            "sigreg_L": sigreg_L,
        }

    def toy_forward(self, batch, eval_delta0=False):
        """Full gold/predicted chain on the fixture. Not a 1-step readout."""
        x_ids, x_mask = batch["x_ids"], batch["x_mask"]
        s0_ids, s0_mask = batch["s0_ids"], batch["s0_mask"]
        step_ids, step_mask = batch["step_ids"], batch["step_mask"]
        answer_ids, answer_mask = batch["answer_ids"], batch["answer_mask"]
        trace_length = batch["trace_length"]
        device = x_ids.device
        delta = self.resolve_delta(
            x_ids.shape[0], device, eval_delta0=eval_delta0
        )
        gold = self.encode_steps(s0_ids, s0_mask, step_ids, step_mask, trace_length)
        gold_steps = gold[:, 1:]
        tf_pred, tf_done = self.teacher_forced(
            x_ids, x_mask, gold, delta, trace_length
        )
        t0 = int(trace_length[0])
        dec_logits = self.decoder.forward(
            gold_steps[:, 0], step_ids[:, 0], step_mask[:, 0], delta
        )
        gold_ans_logits = self.readout.forward(
            x_ids,
            x_mask,
            gold_steps[:, :t0],
            answer_ids,
            answer_mask,
            delta,
        )
        pred_ans_logits = self.readout.forward(
            x_ids,
            x_mask,
            tf_pred[:, :t0],
            answer_ids,
            answer_mask,
            delta,
        )
        rec = canvas_ce(dec_logits, step_ids[:, 0])
        pred_rows = self.greedy_answer(x_ids, x_mask, tf_pred, delta, trace_length)
        return {
            "gold": gold,
            "gold_chain": gold_steps[:, :t0],
            "z_hat": tf_pred,
            "pred_chain": tf_pred[:, :t0],
            "p_done": tf_done,
            "dec_logits": dec_logits,
            "ans_logits": gold_ans_logits,
            "pred_ans_logits": pred_ans_logits,
            "pred_rows": pred_rows,
            "rec": rec,
            "delta": delta,
            "trace_length": trace_length,
        }
