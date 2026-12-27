"""
Purpose: Unoptimized StepJEPA snapshot used only for equivalence tests.
Inputs: Same config as the live graph.
Outputs: Reference forwards for tests/test_equivalence.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.backbone import SMDMBackbone
from model.decoder import Decoder
from model.encoder import Encoder
from model.modules import StepJEPAModules, causal_mask, pad_key_mask
from model.predictor import Predictor
from model.readout import Readout
from training.losses_reference import (
    canvas_ce,
    halt_loss,
    jepa_loss,
    lambda_j_at,
    next_token_targets,
    sigreg_loss,
    token_ce,
)
from training.schedule import p_ro_at


class StepJEPAReference(nn.Module):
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
        z0 = self.encoder.forward(s0_ids, s0_mask)
        max_t = step_ids.shape[1]
        zs = [z0]
        for t in range(max_t):
            zt = self.encoder.forward(step_ids[:, t], step_mask[:, t])
            valid = (trace_length > t).to(dtype=zt.dtype).view(-1, 1, 1)
            zs.append(zt * valid)
        return torch.stack(zs, dim=1)

    def teacher_forced(self, x_ids, x_mask, gold, delta, trace_length):
        preds = []
        dones = []
        steps = int(trace_length.max().item())
        for t in range(1, steps + 1):
            z_hat, p_done = self.predictor.forward_step(
                x_ids, x_mask, gold[:, :t], delta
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

    def rollout_from_prev(self, x_ids, x_mask, z0, prev, steps, delta):
        """Condition on gold z0 plus the previous rollout. z0 stays gold."""
        preds = []
        dones = []
        for t in range(1, steps + 1):
            context = torch.cat([z0.unsqueeze(1), prev[:, : t - 1]], dim=1)
            z_hat, p_done = self.predictor.forward_step(x_ids, x_mask, context, delta)
            preds.append(z_hat)
            dones.append(p_done)
        return torch.stack(preds, dim=1), torch.stack(dones, dim=1)

    def training_rollouts(self, x_ids, x_mask, gold, z0, delta, trace_length):
        """Pass 1 teacher-forced. Later passes condition on the previous outer pass."""
        tf_pred, tf_done = self.teacher_forced(
            x_ids, x_mask, gold, delta, trace_length
        )
        steps = int(trace_length.max().item())
        preds = [tf_pred]
        dones = [tf_done]
        prev = tf_pred
        for _s in range(2, int(self.S_ro) + 1):
            pred, done = self.rollout_from_prev(
                x_ids, x_mask, z0, prev, steps, delta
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
        for t in range(steps):
            slot = gold_or_pred[:, t + 1] if include_s0 else gold_or_pred[:, t]
            logits = self.decoder.forward(slot, step_ids[:, t], step_mask[:, t], delta)
            per = []
            for b in range(batch):
                if t < int(trace_length[b].item()):
                    per.append(canvas_ce(logits[b : b + 1], step_ids[b : b + 1, t]))
            if per:
                losses.append(torch.stack(per).mean())
        return torch.stack(losses).mean()

    def answer_ce(self, x_ids, x_mask, chain, answer_ids, answer_mask, delta, trace_length):
        """Readout [x; z_1:T] -> y. T is per-example trace_length, not padded width."""
        losses = []
        for b in range(x_ids.shape[0]):
            t_len = int(trace_length[b].item())
            logits = self.readout.forward(
                x_ids[b : b + 1],
                x_mask[b : b + 1],
                chain[b : b + 1, :t_len],
                answer_ids[b : b + 1],
                answer_mask[b : b + 1],
                delta[b : b + 1],
                p_drop=self.cfg["losses"]["p_drop"],
                drop_prompt=self.training,
            )
            losses.append(canvas_ce(logits, answer_ids[b : b + 1]))
        return torch.stack(losses).mean()

    def cot_loss(self, x_ids, x_mask, cot_ids, cot_mask):
        """Pack unpadded x then CoT so positions follow per-example |x|, not pad width."""
        pad = self.backbone.pad_id
        seqs = []
        for b in range(x_ids.shape[0]):
            x_len = int(x_mask[b].sum().item())
            c_len = int(cot_mask[b].sum().item())
            seqs.append(torch.cat([x_ids[b, :x_len], cot_ids[b, :c_len]], dim=0))
        max_len = max(int(s.numel()) for s in seqs)
        ids = x_ids.new_full((len(seqs), max_len), pad)
        keep = x_ids.new_zeros((len(seqs), max_len))
        for b, seq in enumerate(seqs):
            ids[b, : seq.numel()] = seq
            keep[b, : seq.numel()] = 1
        embeds = self.backbone.embed_tokens(ids)
        batch, length, _ = embeds.shape
        pos = torch.arange(length, device=ids.device).unsqueeze(0).expand(batch, -1)
        mask = causal_mask(length, ids.device, embeds.dtype)
        mask = mask.view(1, 1, length, length).expand(batch, 1, length, length).clone()
        mask = pad_key_mask(mask, keep)
        hidden = self.backbone.forward_hidden(embeds, mask, pos)
        logits = self.backbone.logits(hidden[:, :-1])
        x_lens = [int(x_mask[b].sum().item()) for b in range(x_ids.shape[0])]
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
        context = z0.unsqueeze(1)
        preds = []
        last_p_done = None
        t_max = int(self.cfg["evaluation"]["T_max"])
        tau = float(self.cfg["losses"]["tau"])
        stop_reason = "max_steps"
        for _ in range(t_max):
            z_hat, p_done = self.predictor.forward_step(x_ids, x_mask, context, delta)
            preds.append(z_hat)
            context = torch.cat([context, z_hat.unsqueeze(1)], dim=1)
            last_p_done = float(p_done.reshape(-1)[0].detach().cpu())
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

    def _sigreg_slots(self, gold, tf_pred, roll, trace_length):
        gold_slots = []
        tf_slots = []
        roll_slots = []
        for b in range(gold.shape[0]):
            t_len = int(trace_length[b].item())
            gold_slots.append(gold[b, : t_len + 1].reshape(-1, gold.shape[-1]))
            tf_slots.append(tf_pred[b, :t_len].reshape(-1, tf_pred.shape[-1]))
            roll_slots.append(roll[b, :t_len].reshape(-1, roll.shape[-1]))
        return (
            torch.cat(gold_slots, dim=0),
            torch.cat(tf_slots, dim=0),
            torch.cat(roll_slots, dim=0),
        )

    def scheduled_sampling(self, x_ids, x_mask, gold, tf_pred, delta, p_ro):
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
            replaced += int(choose.sum().item())
            total += batch
        preds = []
        dones = []
        for t in range(1, steps + 1):
            z_hat, p_done = self.predictor.forward_step(
                x_ids, x_mask, mixed[:, :t], delta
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
        jepa_terms = []
        for b in range(x_ids.shape[0]):
            t_len = int(trace_length[b].item())
            jepa_terms.append(jepa_loss(jepa_src[b, :t_len], gold_steps[b, :t_len]))
        jepa = torch.stack(jepa_terms).mean()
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
                x_ids, x_mask, gold, tf_pred, delta, p_ro
            )
            ss_jepa_terms = []
            for b in range(x_ids.shape[0]):
                t_len = int(trace_length[b].item())
                ss_jepa_terms.append(jepa_loss(ss_pred[b, :t_len], gold_steps[b, :t_len]))
            ss_jepa = torch.stack(ss_jepa_terms).mean()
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
        t0 = int(trace_length[0].item())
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
