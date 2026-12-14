import copy
import json
import random

import numpy as np
import torch


class ModelEMA:
    """Exponential moving average of model parameters and floating-point buffers."""

    def __init__(self, model, decay=0.97):
        if not 0.0 <= decay < 1.0:
            raise ValueError('EMA decay must be in [0, 1)')
        self.decay = float(decay)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        one_minus = 1.0 - decay
        model_state = model.state_dict()
        for key, ema_val in self.ema.state_dict().items():
            model_val = model_state[key].detach()
            if ema_val.dtype.is_floating_point:
                ema_val.mul_(decay).add_(model_val, alpha=one_minus)
            else:
                ema_val.copy_(model_val)


def resolve_amp_config(mode, bf16_supported):
    if mode == 'off':
        return False, None, False
    if mode == 'bf16':
        if not bf16_supported:
            raise RuntimeError('CUDA bfloat16 is not supported on this GPU; use --amp auto, fp16, or off')
        return True, torch.bfloat16, False
    if mode == 'fp16':
        return True, torch.float16, True
    if mode == 'auto':
        if bf16_supported:
            return True, torch.bfloat16, False
        return True, torch.float16, True
    raise ValueError(f'Unsupported AMP mode: {mode}')


def configure_training(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def save_checkpoint(path, state):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)
