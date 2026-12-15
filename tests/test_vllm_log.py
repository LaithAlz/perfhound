"""Reading vLLM startup logs (D61), using lines copied from real logs (ab-0.34-vs-0.35-v1)."""

from perfhound.vllm_log import parse_startup

V034 = """\
(APIServer pid=459) INFO 12-14 01:34:51 [startup.py:96] non-default args: {'model': 'meta-llama/Llama-3.1-8B-Instruct', 'max_model_len': 4096}
(EngineCore pid=480) INFO 12-14 01:34:58 [model.py:600] Resolved architecture: LlamaForCausalLM
(EngineCore pid=480) INFO 12-14 01:35:02 [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='meta-llama/Llama-3.1-8B-Instruct'
(EngineCore pid=480) INFO 12-14 01:35:06 [cuda.py:549] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER'].
(EngineCore pid=480) INFO 12-14 01:35:12 [default_loader.py:543] Loading weights took 5.35 seconds
(EngineCore pid=480) INFO 12-14 01:35:13 [model_runner.py:441] Model loading took 15.0 GiB memory and 8.298293 seconds
(EngineCore pid=480) INFO 12-14 01:35:16 [gpu_worker.py:795] Available KV cache memory: 6.69 GiB
(EngineCore pid=480) INFO 12-14 01:35:25 [model_runner.py:1216] Graph capturing finished in 8 secs, took 0.51 GiB
(EngineCore pid=480) INFO 12-14 01:35:27 [kv_cache_utils.py:1168] GPU KV cache size: 36,864 tokens, Maximum concurrency for 4,096 tokens per request: 9.00x
(EngineCore pid=480) INFO 12-14 01:35:27 [core.py:451] init engine (profile, create kv cache, warmup model) took 13.57 s (compilation: 0.23 s)
"""

V035 = """\
(EngineCore pid=288) INFO 12-14 01:30:05 [model.py:600] Resolved architecture: LlamaForCausalLM
(EngineCore pid=288) INFO 12-14 01:30:11 [core.py:156] Initializing a V1 LLM engine (v0.35.0) with config: model='meta-llama/Llama-3.1-8B-Instruct'
(EngineCore pid=288) INFO 12-14 01:30:13 [base.py:189] Using Transformers modeling backend.
(EngineCore pid=288) INFO 12-14 01:30:13 [base.py:200] Backends selected for TransformersForCausalLM (meta-llama/Llama-3.1-8B-Instruct):
  layer     | count | backend                  | modules
  attention |    32 | FLASH_ATTN               | model.layers.[0-31].self_attn.attn
(EngineCore pid=288) INFO 12-14 01:30:22 [default_loader.py:572] Loading weights took 5.87 seconds
(EngineCore pid=288) INFO 12-14 01:31:06 [kv_cache_utils.py:1218] GPU KV cache size: 33,792 tokens, Maximum concurrency for 4,096 tokens per request: 8.25x
(EngineCore pid=288) INFO 12-14 01:31:06 [core.py:445] init engine (profile, create kv cache, warmup model) took 44.79 s (compilation: 18.44 s)
"""


def test_reads_timings_and_memory():
    m = parse_startup(V034)["metrics"]
    assert m == {"load_weights_s": 5.35, "model_memory_gib": 15.0, "model_load_s": 8.298293, "graph_capture_s": 8.0,
                 "init_engine_s": 13.57, "compile_s": 0.23, "kv_cache_gib": 6.69, "kv_cache_tokens": 36864.0}


def test_reads_how_the_server_chose_to_run():
    assert parse_startup(V034)["facts"] == {"engine_version": "0.34.0", "model_code": "vllm", "attention_backend": "FLASH_ATTN"}
    assert parse_startup(V035)["facts"] == {"engine_version": "0.35.0", "model_code": "transformers",
                                            "attention_backend": "FLASH_ATTN"}


def test_missing_lines_are_left_out_not_guessed():
    m = parse_startup(V035)["metrics"]
    assert "graph_capture_s" not in m and "kv_cache_gib" not in m
    assert m["compile_s"] == 18.44
    assert parse_startup("") == {"metrics": {}, "facts": {}}


def test_model_loading_line_without_the_word_memory():
    """vLLM 0.27.0 prints the model loading line without "memory"."""
    line = ("(EngineCore pid=430) INFO 12-14 21:25:24 [model_runner.py:329] "
            "Model loading took 15.0 GiB and 6.968533 seconds")
    m = parse_startup(line)["metrics"]
    assert m["model_memory_gib"] == 15.0 and m["model_load_s"] == 6.968533
