"""Structural checks for MoGeModelV3.forward_coarse.

Full-weight equivalence was verified once against a pre-refactor
reference (see plan Task 4); these tests guard the contract cheaply.
"""
import inspect

from moge.model import v3


def test_forward_coarse_exists_with_expected_signature():
    sig = inspect.signature(v3.MoGeModel.forward_coarse)
    assert list(sig.parameters) == ["self", "image", "num_tokens"]


def test_forward_uses_forward_coarse():
    src = inspect.getsource(v3.MoGeModel.forward)
    assert "forward_coarse" in src
