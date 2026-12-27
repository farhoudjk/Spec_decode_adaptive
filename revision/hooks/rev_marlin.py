"""1. Lets SGLang's Marlin MXFP4 kernel load on Ampere: SGLang only allows it from Hopper on. Text is checked separately.
2. REV_GPU_LAYERS=k: the experts of MoE layers k and up live in pinned CPU memory. Before such a layer runs, the experts its
   tokens need are copied into one shared GPU buffer. Outputs are the same as with all experts on the GPU.
   Used to run gpt-oss-120b on a 48 GB GPU. Loading time is kept apart from compute time (load_events, no_load)."""
import os

import torch

GPU_LAYERS = int(os.environ.get("REV_GPU_LAYERS", "0"))
NAMES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
layers, stage = {}, {}  # layer id -> {name: pinned tensor}; name -> shared GPU buffer
needed = None           # {layer id: [experts]} known in advance: no CPU wait
load_events = None      # list to collect (start, end) events of every load
no_load = False         # timing only: skip loading


def _runs(ids):
    a = b = ids[0]
    for i in ids[1:]:
        if i != b + 1:
            yield a, b + 1
            a = i
        b = i
    yield a, b + 1


def load(layer_id, topk_ids):
    if no_load:
        return
    ids = needed[layer_id] if needed is not None else torch.unique(topk_ids).tolist()
    ev = None
    if load_events is not None:
        ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        ev[0].record()
    for name, src in layers[layer_id].items():
        dst = stage[name]
        for a, b in _runs(sorted(ids)):
            if src.dtype == torch.uint8 and name.endswith("scale"):
                dst[a:b].copy_((src[a:b].to(dst.device, non_blocking=True).to(torch.int16) << 7).view(torch.bfloat16))
            else:
                dst[a:b].copy_(src[a:b], non_blocking=True)
    if ev:
        ev[1].record()
        load_events.append(ev)


def install(module):
    module.is_sm90_supported = lambda *a, **k: True
    if not GPU_LAYERS:
        return
    M = module.Mxfp4MoEMethod
    create, process, apply = M.create_weights, M.process_weights_after_loading, M.apply

    def create_weights(self, layer, *args, **kwargs):
        if layer.layer_id < GPU_LAYERS:
            return create(self, layer, *args, **kwargs)
        with torch.device("cpu"):
            create(self, layer, *args, **kwargs)
        for name in ("w13_weight_bias", "w2_weight_bias"):
            getattr(layer, name).data = getattr(layer, name).data.cuda()

    def process_weights_after_loading(self, layer):
        process(self, layer)
        if layer.layer_id < GPU_LAYERS:
            return
        mine = layers[layer.layer_id] = {}
        for name in NAMES:
            t = getattr(layer, name).data
            assert t.is_cuda and t.shape[0] == layer.num_local_experts
            if name.endswith("scale"):  # powers of two in bf16: only the exponent byte is kept on the CPU
                bits = t.view(torch.int16)
                assert t.dtype == torch.bfloat16 and not (bits & 127).any() and (bits >= 0).all()
                small = (bits >> 7).to(torch.uint8)
            else:
                small = t
            mine[name] = torch.empty(small.shape, dtype=small.dtype, pin_memory=True).copy_(small)
            if name not in stage:
                stage[name] = torch.empty_like(t)
            assert stage[name].shape == t.shape
            delattr(layer, name)
            setattr(layer, name, stage[name])
        torch.cuda.empty_cache()

    def apply_(self, layer, dispatch_output):
        if layer.layer_id >= GPU_LAYERS:
            load(layer.layer_id, dispatch_output.topk_output.topk_ids)
        return apply(self, layer, dispatch_output)

    M.create_weights, M.process_weights_after_loading, M.apply = create_weights, process_weights_after_loading, apply_
