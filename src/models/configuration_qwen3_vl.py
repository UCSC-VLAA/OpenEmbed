# src/models/configuration_qwen3_vl.py

try:  # transformers>=? exposes PreTrainedConfig; older/stable expose PretrainedConfig
    from transformers import PreTrainedConfig  # [FIX] the capital-T spelling throughout
except ImportError:
    from transformers import PretrainedConfig as PreTrainedConfig

class Qwen3VLVisionConfig(PreTrainedConfig):
    model_type = "qwen3_vl_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=3584,
        num_position_embeddings=2304,
        deepstack_visual_indexes=None,
        patch_flatten_order="cthw",
        initializer_range=0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range
        self.deepstack_visual_indexes = (
            list(deepstack_visual_indexes) if deepstack_visual_indexes is not None else [8, 16, 24]
        )
        # Order used when pixel_values are already flattened as [N, T*P*P*C].
        # Useful for debugging processor/layout mismatches.
        self.patch_flatten_order = patch_flatten_order


class Qwen3VLTextConfig(PreTrainedConfig):
    model_type = "qwen3_vl_text"
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size=151936,
        hidden_size=4096,
        intermediate_size=22016,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=128000,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        rope_parameters=None,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        pad_token_id=None,
        remat=True,
        remat_policy="save_qkv_proj",
        scan_layers=False,
        scan_fallback_on_deepstack=False,
        attention_impl="xla",
        flash_pad_multiple=128,
        **kwargs,
    ):
        if rope_parameters is None:
            if rope_scaling is not None:
                rope_parameters = rope_scaling
            else:
                rope_parameters = kwargs.get("rope_scaling", {})
        raw_rope_parameters = dict(rope_parameters) if isinstance(rope_parameters, dict) else {}
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        # Keep raw mRoPE fields before HF validation may drop unknown keys.
        self.rope_parameters = None
        self.rope_scaling = raw_rope_parameters
        self.raw_rope_parameters = raw_rope_parameters
        self.mrope_section = raw_rope_parameters.get("mrope_section", [24, 20, 20])
        self.mrope_interleaved = bool(raw_rope_parameters.get("mrope_interleaved", False))
        self.pad_token_id = pad_token_id
        self.remat = remat
        self.remat_policy = remat_policy
        self.scan_layers = scan_layers
        self.scan_fallback_on_deepstack = scan_fallback_on_deepstack
        self.attention_impl = attention_impl
        self.flash_pad_multiple = flash_pad_multiple
        
        super().__init__(**kwargs)
        # Restore rope parameters for downstream code access.
        self.rope_parameters = raw_rope_parameters


class Qwen3VLConfig(PreTrainedConfig):
    model_type = "qwen3_vl"
    sub_configs = {"vision_config": Qwen3VLVisionConfig, "text_config": Qwen3VLTextConfig}

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        tie_word_embeddings=False,
        **kwargs,
    ):
        if isinstance(vision_config, dict):
            self.vision_config = self.sub_configs["vision_config"](**vision_config)
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"]()
        else:
            self.vision_config = vision_config

        if isinstance(text_config, dict):
            self.text_config = self.sub_configs["text_config"](**text_config)
        elif text_config is None:
            self.text_config = self.sub_configs["text_config"]()
        else:
            self.text_config = text_config

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.tie_word_embeddings = tie_word_embeddings
        super().__init__(**kwargs)