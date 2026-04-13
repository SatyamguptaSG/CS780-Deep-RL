from collections import deque
import os
import numpy as np
import torch
import torch.nn as nn

ACTIONS = ('L45', 'L22', 'FW', 'R22', 'R45')
NUM_ACTIONS = len(ACTIONS)
_MODEL = None
_LAST_RNG_ID = None
_HISTORY = None
_PREV_ACTION = -1
_STEP_COUNT = 0
_HISTORY_LEN = 4
_MAX_STEPS = 1000

def one_hot_prev_action(prev_action: int) -> np.ndarray:
    out = np.zeros(NUM_ACTIONS, dtype=np.float32)
    if 0 <= prev_action < NUM_ACTIONS:
        out[prev_action] = 1.0
    return out

class DuelingQNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.value = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.adv = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, NUM_ACTIONS))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.feature(x)
        v = self.value(h)
        a = self.adv(h)
        return v + a - a.mean(dim=-1, keepdim=True)

def _input_dim() -> int:
    return _HISTORY_LEN * 18 + NUM_ACTIONS + 1

def _reset(obs: np.ndarray):
    global _HISTORY, _PREV_ACTION, _STEP_COUNT
    _HISTORY = deque(maxlen=_HISTORY_LEN)
    zero = np.zeros(18, dtype=np.float32)
    for _ in range(_HISTORY_LEN - 1):
        _HISTORY.append(zero.copy())
    _HISTORY.append(obs.astype(np.float32))
    _PREV_ACTION = -1
    _STEP_COUNT = 0

def _encode() -> np.ndarray:
    hist = np.concatenate(list(_HISTORY), axis=0).astype(np.float32)
    prev_action_oh = one_hot_prev_action(_PREV_ACTION)
    progress = np.array([min(1.0, _STEP_COUNT / max(1, _MAX_STEPS))], dtype=np.float32)
    return np.concatenate([hist, prev_action_oh, progress], axis=0)

def _load_once():
    global _MODEL
    if _MODEL is not None:
        return
    wpath = os.path.join(os.path.dirname(__file__), 'weights_best.pth')
    _MODEL = DuelingQNet(_input_dim())
    _MODEL.load_state_dict(torch.load(wpath, map_location='cpu'))
    _MODEL.eval()

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _LAST_RNG_ID, _PREV_ACTION, _STEP_COUNT, _HISTORY
    _load_once()
    if (_LAST_RNG_ID is None) or (id(rng) != _LAST_RNG_ID):
        _reset(obs)
        _LAST_RNG_ID = id(rng)
    else:
        _HISTORY.append(obs.astype(np.float32))
    state = _encode()
    x = torch.from_numpy(state).unsqueeze(0)
    with torch.no_grad():
        q = _MODEL(x)[0]
        action_idx = int(torch.argmax(q).item())
    _PREV_ACTION = action_idx
    _STEP_COUNT += 1
    return ACTIONS[action_idx]
