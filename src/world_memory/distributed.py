"""Collective setup and error propagation for rank-zero filesystem work."""

import torch.distributed as dist


def rank_zero(function):
    rank = dist.get_rank() if dist.is_initialized() else 0
    result = [None]
    if rank == 0:
        try:
            result[0] = {"value": function(), "error": None}
        except Exception as error:
            result[0] = {"value": None, "error": f"{type(error).__name__}: {error}"}
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if result[0]["error"]:
        raise RuntimeError(result[0]["error"])
    return result[0]["value"]
