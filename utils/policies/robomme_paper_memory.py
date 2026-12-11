"""Runtime patch: paper max-pooling memory buffer over the `third_party/robomme` submodule.

This module is a patch/adapter, not a fork: it subclasses the submodule's
`MemoryBuffer` so serving and training pool the way the paper describes while the
checkout stays at its pin.

Adapted from Apache-2.0 RoboMME ecf086c3 shared/mem_buffer.py:add_buffer.
The release stores pool_type but never passes it into pool_tokens_to_size; this
project-owned override passes it explicitly for both training and serving.
"""
from __future__ import annotations

import os

import einops
import jax
import jax.numpy as jnp
import numpy as np

from openpi.shared import image_tools
from mme_vla_suite.shared.data_utils import pool_tokens_to_size
from mme_vla_suite.shared.mem_buffer import MemoryBuffer


class PaperMemoryBuffer(MemoryBuffer):
    def __init__(self, *, pool_type="max", max_steps=4096, **kwargs):
        if pool_type != "max":
            raise ValueError("the selected paper memory path requires max pooling")
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        super().__init__(pool_type=pool_type, max_steps=max_steps, **kwargs)
        self._paper_max_steps = max_steps

    _POOL_LEVELS = (("8x8", 64), ("4x4", 16), ("2x2", 4))

    def _encode_and_pool(self):
        """SigLIP plus all three pooling levels in one jit, on a fixed frame count.

        The released buffer runs the encoder and then three separate
        pool_tokens_to_size calls, each followed by its own device_get, so every
        ingested frame forces four device-to-host syncs. Fusing them keeps the
        arithmetic identical (same pool_tokens_to_size calls, same max pooling)
        and leaves a single transfer for the whole pytree.

        Normalization and resize_with_pad live inside the jit as well, and the
        caller always pads to `_ENCODE_CHUNK` frames: variable run lengths would
        otherwise trigger a fresh compilation plus a multi-minute persistent
        cache write for every new length.
        """
        fn = self.__dict__.get("_encode_and_pool_fn")
        if fn is None:
            vision_enc = self.vision_enc
            levels = self._POOL_LEVELS
            views = self.num_views

            @jax.jit
            def encode_and_pool(pixels):
                frames = pixels.shape[0]
                pixels = pixels.astype("float32") / 255.0 * 2.0 - 1.0
                pixels = einops.rearrange(pixels, "t v h w c -> (t v) h w c")
                pixels = image_tools.resize_with_pad(pixels, 224, 224)
                pixels = einops.rearrange(pixels, "(t v) h w c -> t v h w c", t=frames, v=views)
                out = vision_enc(pixels)
                return {
                    label: pool_tokens_to_size(out, count, pool_type="max")
                    for label, count in levels
                }

            self._encode_and_pool_fn = fn = encode_and_pool
        return fn

    _ENCODE_CHUNK = 16  # frames per encode call: exactly one compiled shape

    def _validate_batch(self, images, states, step_idx_list):
        if self.vision_enc is None:
            raise RuntimeError("memory vision encoder was not initialized")
        time, views = images.shape[:2]
        if views != self.num_views or len(step_idx_list) != time or len(states) != time:
            raise ValueError("memory batch/view/state lengths do not agree")
        if len(set(step_idx_list)) != len(step_idx_list):
            raise ValueError("duplicate memory indices within batch")
        for step in step_idx_list:
            if not 0 <= step < self._paper_max_steps:
                raise ValueError(
                    "episode memory capacity exceeded; reset the episode "
                    f"(step={step}, capacity={self._paper_max_steps}, "
                    f"batch={len(step_idx_list)}, first={step_idx_list[:2]})")
        return time, views

    def encode_frames(self, images, states, step_idx_list):
        """Frozen-encoder features for a run of frames in a single device call.

        Deliberately mutates no buffer state: staging a run must not make future
        frames visible to the per-frame token-drop heap. Only commit_frame writes
        history, so ingest order and causality are identical to encoding one
        frame at a time.
        """
        time, views = self._validate_batch(images, states, step_idx_list)
        fn = self._encode_and_pool()
        chunk = self._ENCODE_CHUNK
        blocks = []
        for start in range(0, time, chunk):
            block = np.asarray(images[start:start + chunk], dtype=np.uint8)
            missing = chunk - block.shape[0]
            if missing:
                block = np.concatenate(
                    [block, np.zeros((missing,) + block.shape[1:], np.uint8)])
            blocks.append(jax.device_get(fn(jnp.asarray(block))))
        pooled = {label: np.concatenate([part[label] for part in blocks])[:time]
                  for label in blocks[0]}
        encoded = []
        for row in range(time):
            features = {"image_pixels": images[row].copy(), "state_emb": states[row]}
            for label in pooled:
                features[f"image_emb_{label}"] = pooled[label][row]
            encoded.append(features)
        return encoded

    def commit_frame(self, step_idx, encoded):
        if not 0 <= step_idx < self._paper_max_steps:
            raise ValueError(
                "episode memory capacity exceeded; reset the episode "
                f"(step_idx={step_idx}, capacity={self._paper_max_steps})")
        if step_idx in self._history_feats:
            raise ValueError(f"memory frame already ingested: {step_idx}")
        features = dict(encoded)
        for label in ("8x8", "4x4", "2x2"):
            features[f"pos_emb_{label}"] = self.pos_emb_dict[label][
                step_idx * self.num_views:(step_idx + 1) * self.num_views]
        self._history_feats[step_idx] = features
        if self.compute_token_drop_score:
            self._process_token_drop_score(step_idx)

    def _prepare_token_dropping(self, history_feats, sorted_kept_indices, token_budget):
        """Same output as the released row-by-row builder, vectorized.

        The released version copies up to token_budget rows one at a time, which
        dominated the loader (about 37 ms per sample). The selection itself is
        untouched: the same kept indices, the same order, the same dtypes.
        """
        kept = sorted_kept_indices[:token_budget]
        img_emb = np.zeros((token_budget, self.img_emb_dim), dtype=np.float32)
        pos_emb = np.zeros((token_budget, self.pos_emb_dim), dtype=np.float32)
        state_emb = np.zeros((token_budget, self.state_emb_dim), dtype=np.float32)
        mask = np.zeros((token_budget), dtype=np.bool_)
        if not kept:
            return img_emb, pos_emb, state_emb, mask
        steps = [item[0] for item in kept]
        views = np.fromiter((item[1] for item in kept), dtype=np.int64, count=len(kept))
        patches = np.fromiter((item[2] for item in kept), dtype=np.int64, count=len(kept))
        unique = sorted(set(steps))
        lookup = {step: row for row, step in enumerate(unique)}
        rows = np.fromiter((lookup[step] for step in steps), dtype=np.int64, count=len(kept))
        image_src = np.stack([np.asarray(history_feats[s]["image_emb_8x8"]) for s in unique])
        pos_src = np.stack([np.asarray(history_feats[s]["pos_emb_8x8"]) for s in unique])
        state_src = np.stack([np.asarray(history_feats[s]["state_emb"]) for s in unique])
        count = len(kept)
        img_emb[:count] = image_src[rows, views, patches]
        pos_emb[:count] = pos_src[rows, views, patches]
        state_emb[:count] = state_src[rows]
        mask[:count] = True
        return img_emb, pos_emb, state_emb, mask

    def add_buffer(self, images, states, step_idx_list):
        encoded = self.encode_frames(images, states, step_idx_list)
        for step, frame_features in zip(step_idx_list, encoded):
            self.commit_frame(step, frame_features)


class PaperServingPolicy:
    """Delegate native serving, reinstating the same max-pooling path on reset."""
    def __init__(self, policy):
        self._policy = policy
        install_policy_paper_buffer(policy)

    def __getattr__(self, name):
        return getattr(self._policy, name)

    def reset(self):
        result = self._policy.reset()
        install_policy_paper_buffer(self._policy)
        return result


def install_policy_paper_buffer(policy, *, max_steps=4096):
    """Replace only a newly reset, empty native perceptual buffer.

    Serving may need more capacity than training: an episode limit derived from
    ``episode-multiplier * longest * 2`` simulator steps ingests about
    ``episode-multiplier * longest`` frames, which can exceed the corpus maximum.
    """
    max_steps = int(os.environ.get("MME_SERVE_MEMORY_MAX_STEPS", max_steps))
    if policy.config is None:
        return
    if policy.config.representation_type != "perceptual":
        raise ValueError("paper buffer supports perceptual memory only")
    if policy.mem_buffer._history_feats:
        raise ValueError("cannot replace live memory; reset first")
    config = policy.config
    policy.mem_buffer = PaperMemoryBuffer(
        num_views=config.num_views,
        img_emb_dim=config.memory_feature.img.input_dim,
        pos_emb_dim=config.memory_feature.pos.input_dim,
        state_emb_dim=config.memory_feature.state.input_dim,
        compute_token_drop_score=config.perceptual_memory.type == "token_dropping",
        token_drop_stride=config.streaming_obs_horizon // 2,
        prepare_buffer=True, vision_enc_fn=policy._vision_encode,
        max_steps=max_steps,
    )
