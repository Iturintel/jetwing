# Upstream Engine Fixtures

These fixtures lock `jetwing` against verified upstream engine source trees so unit tests run offline without installing vLLM or SGLang.

| File | Upstream source & tag | Notes |
| --- | --- | --- |
| `vllm_v0.34.0_configs.txt` | `vllm-project/vllm` `v0.34.0` (`vllm/model_executor/layers/fused_moe/configs/`) | Complete sorted listing of bundled MoE kernel config filenames. |
| `sglang_v1.0.0_configs.txt` | `sgl-project/sglang` `v1.0.0` (`sglang/srt/layers/moe/moe_runner/triton_utils/configs/`) | Complete sorted listing of bundled `triton_*/*.json` MoE config paths. |
| `vllm_bench_serve_result.json` | `vllm-project/vllm` `v0.34.0` (`vllm/benchmarks/serve.py:1319-1433,2305-2445`) | Schema-verified synthetic benchmark JSON fixture. Real GPU recordings replace these synthetic fixtures when executed on GPU hardware. |
| `sglang_bench_serving_result.jsonl` | `sgl-project/sglang` `v1.0.0` (`sglang/benchmark/serving.py:1865-1915`) | Schema-verified synthetic benchmark JSONL fixture. Real GPU recordings replace these synthetic fixtures when executed on GPU hardware. |
