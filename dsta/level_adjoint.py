"""First-order gather/scatter adjoint for a single-assignment levelized DAG.

A scalar dependency orders the autograd nodes. Values live in one arena per
signal. Only the rows touched by a level are gathered in its backward pass.
Each endpoint backward starts a fresh adjoint, including on a retained graph.
"""
import torch
from torch.autograd.function import once_differentiable


class LevelArena:
    def __init__(self, *signals):
        self.values = tuple(x for x in signals if x is not None)
        self.token = self.values[0].new_zeros((), requires_grad=True)
        self.zero = self.token.detach()
        self.adjoint = ()

    def gather(self, rows):
        return _Read.apply(self.token, self, rows)

    def write(self, rows, *updates):
        self.token = _Write.apply(self.token, self, rows, *updates)

    def finish(self):
        return _Finish.apply(self.token, self)


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token, arena, rows):
        ctx.arena, ctx.rows = arena, rows
        ctx.set_materialize_grads(False)
        return tuple(x.index_select(0, rows) for x in arena.values)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad):
        for dst, g in zip(ctx.arena.adjoint, grad):
            if g is not None:
                dst.index_add_(0, ctx.rows, g)
        return ctx.arena.zero, None, None


class _Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token, arena, rows, *updates):
        ctx.arena, ctx.rows = arena, rows
        for dst, values in zip(arena.values, updates):
            dst.index_copy_(0, rows, values)
        return token

    @staticmethod
    @once_differentiable
    def backward(ctx, unused):
        return (ctx.arena.zero, None, None,
                *(x.index_select(0, ctx.rows) for x in ctx.arena.adjoint))


class _Finish(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token, arena):
        ctx.arena = arena
        ctx.set_materialize_grads(False)
        return arena.values

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad):
        arena = ctx.arena
        arena.adjoint = tuple(torch.zeros_like(x) if g is None else g.contiguous().clone()
                              for x, g in zip(arena.values, grad))
        return arena.zero, None
