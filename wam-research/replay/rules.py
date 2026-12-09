"""Learning / alarm rules for offline replay (issue #7).

A rule sees one foresight residual at a time and decides (1) the alarm score and
(2) which segments, if any, the adapter is trained on. Every method in the study
(No-TTT, Naive-TTT, principles A-D, T3VF-style, ...) is one Rule subclass, so all
of them run on exactly the same episode stream with the same model code.

Timing: the prediction made at replan k is compared with the observation at
replan k + 2 (32 control steps later), so the residual r_k becomes available, and
can be used for an alarm or an update, only at replan k + 2.

An update request is an `Update(ep_key, k, patch_mask)`: train on the residual of
chunk k of episode ep_key (current or earlier episode), averaged over the patches
in patch_mask (None = all 300 patches). The runner owns the model and optimizer.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Update:
    ep_key: str
    k: int
    patch_mask: Optional[np.ndarray] = None  # bool (300,), None = all patches


@dataclass
class Decision:
    score: float                       # alarm score of residual k
    updates: List[Update] = field(default_factory=list)


class Rule:
    """Base class. Subclasses override what they need."""
    name = "base"
    needs_frozen = False   # runner also computes the frozen (original-weights) residual
    trains = False         # rule may request updates (runner builds an optimizer)

    def begin_stream(self):
        pass

    def begin_episode(self, ep_key: str, meta: dict):
        pass

    def on_residual(self, ep_key: str, k: int, r_patch: np.ndarray,
                    r_patch_frozen: Optional[np.ndarray]) -> Decision:
        raise NotImplementedError

    def end_episode(self, ep_key: str, success: bool) -> List[Update]:
        return []

    # resumable streams: rules with memory across episodes must save it
    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict):
        pass


class NoTTT(Rule):
    """Monitor only: original model, no update."""
    name = "no_ttt"

    def on_residual(self, ep_key, k, r_patch, r_patch_frozen):
        return Decision(score=float(r_patch.mean()))


class NaiveTTT(Rule):
    """Learn from every residual on all patches; alarm on the adapted model's residual."""
    name = "naive_ttt"
    trains = True

    def on_residual(self, ep_key, k, r_patch, r_patch_frozen):
        return Decision(score=float(r_patch.mean()), updates=[Update(ep_key, k)])


RULES = {r.name: r for r in (NoTTT, NaiveTTT)}
