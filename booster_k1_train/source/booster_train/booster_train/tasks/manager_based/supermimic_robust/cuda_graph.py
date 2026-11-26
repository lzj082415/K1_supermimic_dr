"""Whole-update CUDA graphs, matching the official CapturedUpdate.

The first calls run eagerly so Adam state and compiled kernels exist. The next
call records one graph. Later calls copy new inputs into that storage and
replay. Replay does not run Python, so counters and ``.item()`` stay outside.
"""
import functools
import torch


def graph_tensors(modules, optimizers):
    state = []
    for module in modules:
        state += [*module.parameters(), *module.buffers()]
    for optimizer in optimizers:
        state += [tensor for slot in optimizer.state.values() for tensor in slot.values() if torch.is_tensor(tensor)]
        state += [group['lr'] for group in optimizer.param_groups if torch.is_tensor(group['lr'])]
    return state


def _identity(state):
    return [tensor.data_ptr() for tensor in state]


@functools.cache
def _capture_stream_and_pool(device):
    return torch.cuda.Stream(device), torch.cuda.graph_pool_handle()


class CapturedUpdate:
    def __init__(self, fn, state, device, warmup=3):
        self.fn = fn
        self.state = state
        self.device = torch.device(device)
        self.warmup = warmup
        self.enabled = self.device.type == 'cuda'
        self.static = None
        self.graph = None
        self.outputs = None
        self.identity = None

    def _stage(self, inputs):
        if self.static is None:
            self.static = {key: value.detach().clone() for key, value in inputs.items()}
            return
        for key, value in inputs.items():
            self.static[key].copy_(value.detach())

    def __call__(self, **inputs):
        if not self.enabled:
            return self.fn(**inputs)
        self._stage(inputs)
        stream, pool = _capture_stream_and_pool(self.device)
        if self.warmup > 0:
            self.warmup -= 1
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                outputs = self.fn(**self.static)
            torch.cuda.current_stream().wait_stream(stream)
            return outputs
        if self.graph is None:
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                self.outputs = self.fn(**self.static)
            self.graph = graph
            self.identity = _identity(self.state())
        elif _identity(self.state()) != self.identity:
            raise RuntimeError('A captured parameter, buffer, or optimizer tensor moved')
        self.graph.replay()
        torch.cuda.current_stream().synchronize()
        return self.outputs
