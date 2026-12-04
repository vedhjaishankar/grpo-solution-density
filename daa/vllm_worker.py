"""vLLM worker extension: the perturbation engine inside vLLM's worker process (GPU only).

Mixed into vLLM's worker with ``LLM(worker_extension_cls="daa.vllm_worker.DAAWorkerExtension")`` and driven over
``collective_rpc`` (the mechanism of thicket-coverage ``src/models/vllm_perturb.py``; PROVENANCE.md). Methods are
prefixed ``daa_`` so they cannot shadow a vLLM worker method. All the work is in ``daa.perturb``.
"""

from __future__ import annotations

import torch

from daa import perturb as P


class DAAWorkerExtension:
    def _daa_model(self) -> torch.nn.Module:
        runner = self.model_runner
        model = getattr(runner, "model", None)
        if model is None and hasattr(runner, "get_model"):
            model = runner.get_model()
        if model is None:
            raise RuntimeError("Could not reach the model inside the vLLM worker.")
        return model

    def _daa_hf_config(self):
        vc = getattr(self, "vllm_config", None)
        mc = getattr(vc, "model_config", None) or getattr(self, "model_config", None)
        return mc.hf_config

    def daa_setup(self, include: list, exclude: list, namespace: str, noise_device: str, tied: bool) -> dict:
        named = P.named_params(self._daa_model())
        tie = P.tied_embedding_check(named, tied)
        names = P.select(named, include, exclude)
        if not names:
            raise RuntimeError("perturb.include / exclude selected no parameters.")
        layout = P.fused_layout({n: tuple(named[n].shape) for n in names}, self._daa_hf_config())
        dev = None if noise_device == "cuda" else noise_device
        self._daa = P.Perturber(named, names, layout, namespace, noise_device=dev)
        return {"n_tensors": len(names), "d": self._daa.d, "dtypes": sorted({str(named[n].dtype) for n in names}),
                "n_fused": sum(len(v) > 1 for v in layout.values()), "tied": tie,
                "hf_pieces": sorted(hf for n in names for hf, _ in layout[n])}

    def daa_set_rms(self, rms: dict) -> bool:
        self._daa.set_reference_rms(rms)
        return True

    def daa_perturb(self, seed_i: int, sigma: float, scheme: str) -> bool:
        self._daa.perturb(int(seed_i), float(sigma), scheme)
        torch.cuda.synchronize()
        return True

    def daa_restore(self) -> bool:
        self._daa.restore()
        torch.cuda.synchronize()
        return True

    def daa_unchanged(self, sample_size: int = 20) -> list:
        return self._daa.unchanged(sample_size)

    def daa_sha256(self, which: str = "model") -> dict:
        torch.cuda.synchronize()
        return self._daa.sha256(which)

    def daa_tensor_digests(self, which: str = "model") -> dict:
        """Read only: sha256 of each engine tensor as vLLM holds it (tests/test_gpu.py compares it with transformers)."""
        torch.cuda.synchronize()
        return self._daa.tensor_digests(which)
