# Hugging Face Model Config Fixtures

Real `config.json` files fetched from Hugging Face Hub and checked in for deterministic, offline unit tests.

| Fixture file | Hugging Face repo ID | Architecture | Kind |
| --- | --- | --- | --- |
| `deepseek_v3.json` | `deepseek-ai/DeepSeek-V3` | `DeepseekV3ForCausalLM` | MoE (MLA, FP8 block `[128, 128]`) |
| `gpt_oss_20b.json` | `openai/gpt-oss-20b` | `GptOssForCausalLM` | MoE (GQA, `mxfp4`) |
| `llama3_1_8b.json` | `meta-llama/Llama-3.1-8B-Instruct` | `LlamaForCausalLM` | Dense (GQA) |
| `mixtral_8x7b.json` | `mistralai/Mixtral-8x7B-Instruct-v0.1` | `MixtralForCausalLM` | MoE (GQA) |
| `qwen2_5_7b.json` | `Qwen/Qwen2.5-7B-Instruct` | `Qwen2ForCausalLM` | Dense (GQA) |
| `qwen3_30b_a3b.json` | `Qwen/Qwen3-30B-A3B` | `Qwen3MoeForCausalLM` | MoE (GQA) |
