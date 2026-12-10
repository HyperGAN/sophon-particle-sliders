"""The joint2 talker slider: shared-net Q/K/V/O branches on the native talker trunk.

The cycle28 trunk in trunk.py stays byte-identical: archived RAWs and FULLs
bind the module name and source of their slider and response classes.
"""
from torch import nn

from particle_sliders.joint2 import SharedNetProjection, shared_net, shared_particles

from . import trunk


class TalkerSlider(trunk.TalkerSlider):
    """One 256 x 4 bank and one shared mixing net for every talker projection."""

    def __init__(self, runtime):
        nn.Module.__init__(self)
        self.particles = shared_particles(device=runtime.pg_device)
        # One shared mixing net, owned and saved once here as "net.*".
        self.net = shared_net(device=runtime.pg_device)
        self.branches = nn.ModuleList()
        self.names = []
        self._hosts = []
        self._strength = 0.
        object.__setattr__(self, "_talker", runtime.m)
        self._original = runtime.m.trunk
        if runtime.response is not None:
            raise ValueError("The native talker already owns a slider")
        try:
            for index, layer in enumerate(runtime.m.layers):
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    # The frozen upstream LoRA switches on only inside layer_fwd_t.
                    # Its original base linear is called on both talker and thinker streams.
                    host = getattr(layer.self_attn, name).base
                    if not isinstance(host, nn.Linear) or host.weight.requires_grad:
                        raise ValueError("Expected a frozen native attention base projection")
                    path = f"layers.{index}.self_attn.{name}.base"
                    branch = SharedNetProjection(path, host, self.particles, self.net, attach=False)
                    self._hosts.append((host, vars(host).get("forward"), branch))
                    self.branches.append(branch)
                    self.names.append(path)
                    host.forward = branch.forward
            runtime.m.trunk = self._adapted
        except BaseException:
            self.close()
            raise


class TalkerResponse(trunk.TalkerResponse):
    family = "sophon_original_talker_first_KF_joint2"

    def __init__(self, runtime):
        self.runtime = runtime
        self.model_identity = runtime.model_identity
        self.slider = self.network = TalkerSlider(runtime)
        runtime.response = self.slider
        self.fresh_initialization = None
