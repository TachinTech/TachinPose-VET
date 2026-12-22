"""Shared frozen LingBot encoder and trainable time-conditioned token querying."""

import json
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

from .layout import PROJECT, load_layout
from ..fusion import SafeCrossAttention
from ..provenance import file_sha256

VENDOR = PROJECT / "third_party/lingbot_touch"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
from tactile_jepa_inference import load_encoder
from tactile_jepa_inference.config import EncoderConfig
from tactile_jepa_inference.model import TargetEncoder


def project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT / path


class LingBotTactile(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.window = config.lingbot_window
        self.chunk = config.lingbot_encode_batch
        self.heads, self.hidden = config.attention_heads, config.fusion_dim
        self.query_count = config.lingbot_queries
        bundle = project_path(config.lingbot_bundle)
        meta = torch.empty(0).device.type == "meta"
        # Official config validation materializes scalar values and therefore
        # needs CPU even when the outer checkpoint is constructed on meta.
        with torch.device("cpu"):
            encoder_config = EncoderConfig.from_dict(
                json.loads((bundle / "config.json").read_text())
            )
            # Keep nonpersistent RoPE frequencies real on checkpoint builds;
            # assign=True later replaces all persistent tensors from the save.
            self.encoder = TargetEncoder(encoder_config) if meta else load_encoder(bundle)
        if encoder_config.tubelet_size != 4 or self.encoder.target_dim != 1536:
            raise ValueError("Expected matching LingBot-Touch-Small config/encoder bundle")
        layout = load_layout(project_path(config.lingbot_layout))
        indices = torch.zeros(5, 258, dtype=torch.long, device="cpu")
        coverage = torch.zeros(5, 258, dtype=torch.bool, device="cpu")
        offset = 0
        for finger, count in enumerate((258, 117, 117, 117, 85)):
            indices[finger, :count] = torch.arange(offset, offset + count, device="cpu")
            coverage[finger, :count] = True
            offset += count
        palm_coverage = torch.zeros(5, 89, dtype=torch.bool, device="cpu")
        palm_coverage[0] = True
        positions = torch.tensor(
            [layout["sides"][s]["pos_xyz"] for s in ("left", "right")],
            dtype=torch.float32,
            device="cpu",
        )
        palm_pos = torch.zeros(2, 5, 89, 3, device="cpu")
        palm_pos[:, 0] = positions[:, 694:]
        for name, value in [
            ("indices", indices),
            ("coverage", coverage),
            ("palm_coverage", palm_coverage),
            ("finger_positions", positions[:, indices]),
            ("palm_positions", palm_pos),
            (
                "slot_ids",
                torch.tensor(layout["sides"]["right"]["slot_ids"], dtype=torch.long, device="cpu"),
            ),
        ]:
            # Persistent buffers are restored with the model and included in
            # the checkpoint: inference cannot silently change its geometry.
            self.register_buffer(name, value.to("meta") if meta else value)
        h = self.hidden
        self.latent_norm = nn.LayerNorm(1536)
        self.kv = nn.Linear(1536, h * 2)
        self.part = nn.Embedding(6, h * 2)
        self.slot = nn.Embedding(32, h * 2)
        self.address = nn.Linear(4, h * 2)
        self.queries = nn.Parameter(torch.randn(self.query_count, h) * 0.02)
        self.target_time = nn.Linear(2, h)
        self.readout = nn.Sequential(
            nn.Linear(h, config.feature_dim), nn.LayerNorm(config.feature_dim)
        )
        self.fuse = SafeCrossAttention(config.feature_dim, h, self.heads)

    @property
    def encoder_frozen(self):
        return not self.encoder.training and not any(
            p.requires_grad for p in self.encoder.parameters()
        )

    def _route(self, signal, positions, coverage):
        outputs = []
        # no_grad, not inference_mode: the detached features must remain legal
        # saved inputs for the trainable readout backward pass.
        with torch.no_grad():
            for begin in range(0, len(signal), self.chunk):
                outputs.append(
                    self.encoder(
                        signal[begin : begin + self.chunk],
                        positions[begin : begin + self.chunk],
                        coverage,
                        modality="piezoresistive",
                    ).latent
                )
        return torch.cat(outputs)

    def prepare_window(self, frames):
        if not 1 <= len(frames) <= self.window:
            raise ValueError("LingBot offline preparation requires 1..8 frames")
        batch = len(frames[0]["images"])
        for frame in frames:
            sensor = frame.get("sensors", {}).get("tactile")
            if sensor is None or sensor["values"].shape != (batch, 783, 1):
                raise ValueError(
                    "LingBot requires the 783-point pressure sidecar, not tactile6 statistics"
                )
            if not torch.equal(frame["right_hand"], frames[0]["right_hand"]):
                raise ValueError("An offline window cannot change physical hand")
            for key in ("session", "side"):
                if key in frame and frame[key] != frames[0][key]:
                    raise ValueError("An offline window cannot cross tracks")
        real_count = len(frames)
        padded = frames + [frames[-1]] * (self.window - real_count)
        values = torch.stack([f["sensors"]["tactile"]["values"][..., 0] for f in padded], 1)
        valid = torch.stack([f["sensors"]["tactile"]["valid"] for f in padded], 1).bool()
        valid = valid & torch.isfinite(values)
        values = torch.where(valid, values.clamp(0, 1), 0)
        sides = frames[0]["right_hand"].long()
        signal = values.new_zeros(batch, self.window, 5, 258, 3)
        signal[..., 2] = values[:, :, self.indices] * self.coverage[None, None]
        palm = values.new_zeros(batch, self.window, 5, 89, 3)
        palm[:, :, 0, :, 2] = values[:, :, 694:]
        finger_pos, palm_pos = self.finger_positions[sides], self.palm_positions[sides]
        latent = torch.cat(
            (
                self._route(signal, finger_pos, self.coverage),
                self._route(palm, palm_pos, self.palm_coverage),
            ),
            1,
        )
        # Flattening follows official tokenizer order: tubelet then finger/taxel.
        tubes = self.window // 4
        tube_valid = valid.reshape(batch, tubes, 4, 783).all(2)
        token_valid = torch.cat(
            (tube_valid[:, :, :694].reshape(batch, -1), tube_valid[:, :, 694:].reshape(batch, -1)),
            1,
        )
        part_ids = torch.cat(
            (
                torch.arange(5, device=values.device)
                .repeat_interleave(torch.tensor([258, 117, 117, 117, 85], device=values.device))
                .repeat(tubes),
                torch.full((tubes * 89,), 5, dtype=torch.long, device=values.device),
            )
        )
        slots = torch.cat((self.slot_ids[:694].repeat(tubes), self.slot_ids[694:].repeat(tubes)))
        pos = torch.cat(
            (
                finger_pos[:, self.coverage][:, None]
                .expand(-1, tubes, -1, -1)
                .reshape(batch, -1, 3),
                palm_pos[:, 0][:, None].expand(-1, tubes, -1, -1).reshape(batch, -1, 3),
            ),
            1,
        )
        times = torch.stack([f["time_seconds"] for f in padded], 1)
        if not torch.isfinite(times).all() or (times.diff(1) < 0).any():
            raise ValueError("Offline tactile timestamps must be finite and ordered")
        relative = ((times - times[:, :1]) / (times[:, -1:] - times[:, :1]).clamp_min(1e-6)).to(
            values.dtype
        )
        tube_time = relative.reshape(batch, tubes, 4).mean(-1)
        token_time = torch.cat(
            (tube_time.repeat_interleave(694, 1), tube_time.repeat_interleave(89, 1)), 1
        )
        projected = self.kv(self.latent_norm(latent))
        attention_dtype = projected.dtype
        kv = projected + self.part(part_ids)[None] + self.slot(slots)[None]
        kv = kv + self.address(torch.cat((pos, token_time[..., None]), -1))
        key, value = kv.chunk(2, -1)
        phase = torch.arange(real_count, device=values.device, dtype=values.dtype) / (
            self.window - 1
        )
        target = torch.stack((phase.expand(batch, -1), relative[:, :real_count]), -1)
        query = self.queries[None, None] + self.target_time(target)[:, :, None]
        query = query.reshape(batch, real_count * self.query_count, self.hidden)
        query, key, value = (
            query.to(attention_dtype),
            key.to(attention_dtype),
            value.to(attention_dtype),
        )
        active = token_valid.any(-1)
        safe_valid = token_valid.clone()
        safe_valid[:, 0] |= ~active

        def split(x):
            return x.reshape(batch, -1, self.heads, self.hidden // self.heads).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            split(query), split(key), split(value), attn_mask=safe_valid[:, None, None, :]
        )
        attended = attended.transpose(1, 2).reshape(
            batch, real_count, self.query_count, self.hidden
        )
        features = self.readout(attended)
        result = []
        for i, frame in enumerate(frames):
            frame_active = valid[:, i].any(-1) & active
            sensor = {
                "values": features[:, i],
                "valid": frame_active[:, None].expand(-1, self.query_count),
            }
            result.append({**frame, "sensors": {**frame["sensors"], "tactile": sensor}})
        return result

    def forward(self, visual, values, valid, slot_ids=None):
        if values.shape[-1] != visual.shape[-1] or values.shape[1] != self.query_count:
            raise ValueError(
                "LingBot requires prepare_window before model.step; streaming raw input is unsupported"
            )
        return self.fuse(visual, values, valid)


def asset_protocol(config):
    bundle = project_path(config.lingbot_bundle)
    return {
        "encoder": file_sha256(bundle / "encoder.pt"),
        "config": file_sha256(bundle / "config.json"),
        "layout": file_sha256(project_path(config.lingbot_layout)),
        "implementation": {
            p.name: file_sha256(p) for p in sorted((VENDOR / "tactile_jepa_inference").glob("*.py"))
        },
        "adapter": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("encoder.py", "layout.py", "cache.py")
        },
        "frozen": True,
        "context": "offline_bidirectional_T8",
        "fullhand_taxels": 783,
        "tail_policy": "repeat_last_for_encoder_only",
        "encoder_batch_chunk": config.lingbot_encode_batch,
    }
