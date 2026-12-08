import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ResponsesRequest,
)
from sglang.srt.entrypoints.openai.serving_chat import (
    _QWEN4_NON_THINKING_SAMPLING_DEFAULTS,
    _QWEN4_THINKING_SAMPLING_DEFAULTS,
    OpenAIServingChat,
)
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses


class _DummyEmbedShardIndices:
    org_vocab_start_index = 0
    org_vocab_end_index = 32
    added_vocab_start_index = 32
    added_vocab_end_index = 32


class TestQwen4PatchBSamplingDefaults(unittest.TestCase):
    def _make_serving_chat(
        self,
        *,
        uses_qwen4: bool = True,
        sampling_defaults: str = "model",
        default_sampling_params=None,
    ):
        obj = object.__new__(OpenAIServingChat)
        obj.uses_qwen4_thinking_kwargs = uses_qwen4
        obj.sampling_defaults = sampling_defaults
        obj.default_sampling_params = (
            dict(default_sampling_params)
            if default_sampling_params is not None
            else {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
        )
        obj.default_chat_template_kwargs = {}
        obj.reasoning_parser = "qwen4"
        return obj

    def test_chat_thinking_defaults_exact(self):
        serving = self._make_serving_chat()
        req = ChatCompletionRequest(
            model="qwen4",
            messages=[{"role": "user", "content": "hi"}],
        )
        self.assertTrue(serving._is_qwen4_thinking_enabled(req))
        resolved = serving._resolve_default_sampling_params(True)
        self.assertEqual(resolved, _QWEN4_THINKING_SAMPLING_DEFAULTS)
        params = req.to_sampling_params(stop=[], model_generation_config=resolved)
        self.assertEqual(params["temperature"], 1.0)
        self.assertEqual(params["top_p"], 0.95)
        self.assertEqual(params["top_k"], 20)
        self.assertEqual(params["min_p"], 0.0)
        self.assertEqual(params["presence_penalty"], 0.0)
        self.assertEqual(params["repetition_penalty"], 1.0)

    def test_chat_non_thinking_defaults_and_overrides(self):
        serving = self._make_serving_chat()
        variants = [
            {"reasoning_effort": "off"},
            {"reasoning_effort": "none"},
            {"reasoning_effort": 0},
            {"chat_template_kwargs": {"enable_thinking": False}},
            {"thinking": {"type": "disabled"}},
        ]
        for extra in variants:
            req = ChatCompletionRequest(
                model="qwen4",
                messages=[{"role": "user", "content": "hi"}],
                **extra,
            )
            self.assertFalse(serving._is_qwen4_thinking_enabled(req), extra)
            resolved = serving._resolve_default_sampling_params(False)
            self.assertEqual(resolved, _QWEN4_NON_THINKING_SAMPLING_DEFAULTS)
            params = req.to_sampling_params(stop=[], model_generation_config=resolved)
            self.assertEqual(params["temperature"], 0.7)
            self.assertEqual(params["top_p"], 0.80)
            self.assertEqual(params["top_k"], 20)
            self.assertEqual(params["min_p"], 0.0)
            self.assertEqual(params["presence_penalty"], 1.5)
            self.assertEqual(params["repetition_penalty"], 1.0)

        # Explicit presence_penalty=0.0 and temperature=0.3 must override mode defaults.
        req_override = ChatCompletionRequest(
            model="qwen4",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="off",
            temperature=0.3,
            presence_penalty=0.0,
        )
        resolved = serving._resolve_default_sampling_params(False)
        params = req_override.to_sampling_params(
            stop=[], model_generation_config=resolved
        )
        self.assertEqual(params["temperature"], 0.3)
        self.assertEqual(params["presence_penalty"], 0.0)
        self.assertEqual(params["top_p"], 0.80)
        self.assertEqual(params["top_k"], 20)

    def test_openai_sampling_defaults_and_non_qwen4_unchanged(self):
        serving_openai = self._make_serving_chat(
            sampling_defaults="openai", default_sampling_params={}
        )
        self.assertEqual(serving_openai._resolve_default_sampling_params(False), {})

        serving_other = self._make_serving_chat(
            uses_qwen4=False, default_sampling_params={"temperature": 0.6}
        )
        self.assertEqual(
            serving_other._resolve_default_sampling_params(False), {"temperature": 0.6}
        )

    def test_responses_request_dual_mode_defaults(self):
        serving = object.__new__(OpenAIServingResponses)
        serving.uses_qwen4_thinking_kwargs = True
        serving.sampling_defaults = "model"
        serving.default_sampling_params = {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
        }
        serving.default_chat_template_kwargs = {}
        serving.reasoning_parser = "qwen4"

        req_think = ResponsesRequest(model="qwen4", input="hi")
        self.assertTrue(
            serving._is_qwen4_responses_thinking_enabled(req_think, None)
        )
        params_think = req_think.to_sampling_params(
            None, serving._resolve_default_sampling_params(True)
        )
        self.assertEqual(params_think["temperature"], 1.0)
        self.assertEqual(params_think["top_p"], 0.95)
        self.assertEqual(params_think["top_k"], 20)
        self.assertEqual(params_think["min_p"], 0.0)
        self.assertEqual(params_think["presence_penalty"], 0.0)
        self.assertEqual(params_think["repetition_penalty"], 1.0)

        req_nothink = ResponsesRequest(
            model="qwen4", input="hi", reasoning={"effort": "none"}
        )
        self.assertFalse(
            serving._is_qwen4_responses_thinking_enabled(req_nothink, None)
        )
        params_nothink = req_nothink.to_sampling_params(
            None, serving._resolve_default_sampling_params(False)
        )
        self.assertEqual(params_nothink["temperature"], 0.7)
        self.assertEqual(params_nothink["top_p"], 0.80)
        self.assertEqual(params_nothink["top_k"], 20)
        self.assertEqual(params_nothink["min_p"], 0.0)
        self.assertEqual(params_nothink["presence_penalty"], 1.5)
        self.assertEqual(params_nothink["repetition_penalty"], 1.0)

        req_override = ResponsesRequest(
            model="qwen4",
            input="hi",
            reasoning={"effort": "none"},
            presence_penalty=0.0,
        )
        params_override = req_override.to_sampling_params(
            None, serving._resolve_default_sampling_params(False)
        )
        self.assertEqual(params_override["presence_penalty"], 0.0)
        self.assertEqual(params_override["temperature"], 0.7)


class TestQwen4PatchAOffload(unittest.TestCase):
    def test_pinned_host_embedding_without_weight_scale_and_apply_guard(self):
        from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
        from sglang.srt.models.qwen4_exp import Qwen4ExpPinnedHostEmbedding

        dummy = nn.Module()
        dummy.quant_method = UnquantizedEmbeddingMethod()
        dummy.weight = nn.Parameter(
            torch.empty((32, 64), dtype=torch.bfloat16, device="meta"),
            requires_grad=False,
        )
        dummy.tp_rank = 0
        dummy.tp_size = 1
        dummy.use_attn_tp_group = False
        dummy.shard_indices = _DummyEmbedShardIndices()
        dummy.num_embeddings = 32
        dummy.num_embeddings_padded = 32
        dummy.org_vocab_size = 32
        dummy.org_vocab_size_padded = 32
        dummy.num_added_embeddings = 0
        dummy.embedding_dim = 64
        dummy.num_embeddings_per_partition = 32
        dummy.num_org_embeddings_per_partition = 32
        dummy.num_added_embeddings_per_partition = 0

        embed = Qwen4ExpPinnedHostEmbedding(dummy, backend="pinned")
        self.assertFalse(hasattr(embed, "weight_scale"))
        self.assertEqual(embed.weight.device.type, "cpu")
        with torch.no_grad():
            embed.weight.zero_()
            embed.weight[3].fill_(1.5)
            embed.weight[7].fill_(-2.25)

        if torch.cuda.is_available():
            self.assertTrue(embed.weight.is_pinned())
            before_bytes = torch.cuda.memory_allocated()
            embed.to("cuda")
            embed.cuda()
            after_bytes = torch.cuda.memory_allocated()
            self.assertEqual(embed.weight.device.type, "cpu")
            self.assertTrue(embed.weight.is_pinned())
            self.assertEqual(after_bytes - before_bytes, 0)

            ids = torch.tensor([3, 7], dtype=torch.long, device="cuda")
            out = embed(ids)
            self.assertEqual(out.device.type, "cuda")
            self.assertAlmostEqual(float(out[0, 0].item()), 1.5, places=3)
            self.assertAlmostEqual(float(out[1, 0].item()), -2.25, places=3)

            # CUDA Graph capture + replay verification
            g = torch.cuda.CUDAGraph()
            static_ids = torch.tensor([7, 3], dtype=torch.long, device="cuda")
            static_out = torch.empty((2, 64), dtype=torch.bfloat16, device="cuda")
            _ = embed(static_ids)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                static_out.copy_(embed(static_ids))
            g.replay()
            torch.cuda.synchronize()
            self.assertAlmostEqual(float(static_out[0, 0].item()), -2.25, places=3)
            self.assertAlmostEqual(float(static_out[1, 0].item()), 1.5, places=3)
        else:
            ids = torch.tensor([3, 7], dtype=torch.long)
            out = embed(ids)
            self.assertAlmostEqual(float(out[0, 0].item()), 1.5, places=3)
            self.assertAlmostEqual(float(out[1, 0].item()), -2.25, places=3)

    def test_visual_offload_stage_and_restore_on_success_and_error(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

        class _MockVisual(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
                self.register_buffer("inv_freq", torch.ones(8, dtype=torch.float32))

            @property
            def device(self):
                return self.proj.weight.device

            @property
            def dtype(self):
                return self.proj.weight.dtype

        class _BaseMock(nn.Module):
            def _get_visual_feature(self, items, grid_thw):
                if items == "fail":
                    raise RuntimeError("boom")
                expected = "cuda" if torch.cuda.is_available() else "cpu"
                assert self.visual.device.type == expected, self.visual.device
                assert self.visual.inv_freq.device.type == expected
                x = torch.ones((2, 16), dtype=torch.bfloat16, device=self.visual.device)
                return self.visual.proj(x)

        class _TestModel(_BaseMock):
            _offload_visual_to_cpu = Qwen4ExpForConditionalGeneration._offload_visual_to_cpu
            _stage_visual_to_gpu = Qwen4ExpForConditionalGeneration._stage_visual_to_gpu
            _restore_visual_to_pinned_cpu = (
                Qwen4ExpForConditionalGeneration._restore_visual_to_pinned_cpu
            )
            _get_visual_feature = Qwen4ExpForConditionalGeneration._get_visual_feature

            def __init__(self):
                super().__init__()
                self.visual = _MockVisual()
                if torch.cuda.is_available():
                    self.visual.to("cuda")
                self._visual_offload_enabled = True
                self._visual_offloaded = False
                self._visual_pinned_params = {}
                self._visual_pinned_buffers = {}
                self._visual_device_target = None

        model = _TestModel()
        model._offload_visual_to_cpu()
        self.assertTrue(model._visual_offloaded)
        self.assertEqual(model.visual.proj.weight.device.type, "cpu")
        self.assertEqual(model.visual.inv_freq.device.type, "cpu")
        if torch.cuda.is_available():
            self.assertTrue(model.visual.proj.weight.is_pinned())

        out = model._get_visual_feature([], torch.ones((1, 3), dtype=torch.long))
        self.assertEqual(out.shape, (2, 16))
        # Restored back to pinned CPU immediately after call
        self.assertTrue(model._visual_offloaded)
        self.assertEqual(model.visual.proj.weight.device.type, "cpu")
        self.assertEqual(model.visual.inv_freq.device.type, "cpu")

        # Also restored cleanly when an exception happens inside super()._get_visual_feature
        with self.assertRaises(RuntimeError):
            model._get_visual_feature("fail", torch.ones((1, 3), dtype=torch.long))
        self.assertTrue(model._visual_offloaded)
        self.assertEqual(model.visual.proj.weight.device.type, "cpu")
        self.assertEqual(model.visual.inv_freq.device.type, "cpu")

    def test_env_flags(self):
        from sglang.srt.models.qwen4_exp import (
            _qwen4_offload_embed_tokens_enabled,
            _qwen4_offload_visual_enabled,
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_QWEN4_OFFLOAD_EMBED_TOKENS", None)
            os.environ.pop("SGLANG_QWEN4_OFFLOAD_VISUAL", None)
            self.assertFalse(_qwen4_offload_embed_tokens_enabled())
            self.assertFalse(_qwen4_offload_visual_enabled())

        with patch.dict(
            os.environ,
            {
                "SGLANG_QWEN4_OFFLOAD_EMBED_TOKENS": "1",
                "SGLANG_QWEN4_OFFLOAD_VISUAL": "true",
            },
        ):
            self.assertTrue(_qwen4_offload_embed_tokens_enabled())
            self.assertTrue(_qwen4_offload_visual_enabled())


if __name__ == "__main__":
    unittest.main()
