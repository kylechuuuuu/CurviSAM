# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from functools import partial

from .modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer


def build_sam_vit_h(checkpoint=None, use_adapter=False, adapter_dim_ratio=0.1):
    return _build_sam(
        encoder_embed_dim=1280,
        encoder_depth=32,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[7, 15, 23, 31],
        checkpoint=checkpoint,
        use_adapter=use_adapter,
        adapter_dim_ratio=adapter_dim_ratio,
    )


build_sam = build_sam_vit_h


def build_sam_vit_l(checkpoint=None, use_adapter=False, adapter_dim_ratio=0.1,
                    use_detail=True, use_curve_heads=True, use_sdf=True,
                    use_ibn=True, max_radius=16.0, detach_aux=True, learn_tau=False,
                    use_adaptive_scale=False, adaptive_hidden=32,
                    adaptive_span=1.0, adaptive_mode="scale",
                    adaptive_separate=True, adaptive_scope="both",
                    use_layer_gate=False, layer_gate_budget=0.5, layer_gate_hidden=32,
                    use_layer_scale=False, layer_scale_init=0.1,
                    use_adapter_conv=False, use_attn_lora=False, attn_lora_rank=32,
                    use_external_adapter=True, use_internal_adapter=True,
                    use_adapter_skip=True, adapter_skip_uniform=False,
                    curve_mode="integrated", adapter_use_feat=True,
                    adapter_feat_kind="src"):
    return _build_sam(
        encoder_embed_dim=1024,
        encoder_depth=24,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[5, 11, 17, 23],
        checkpoint=checkpoint,
        use_adapter=use_adapter,
        adapter_dim_ratio=adapter_dim_ratio,
        use_detail=use_detail,
        use_curve_heads=use_curve_heads,
        use_sdf=use_sdf,
        use_ibn=use_ibn,
        max_radius=max_radius,
        detach_aux=detach_aux,
        learn_tau=learn_tau,
        use_adaptive_scale=use_adaptive_scale,
        adaptive_hidden=adaptive_hidden,
        adaptive_span=adaptive_span,
        adaptive_mode=adaptive_mode,
        adaptive_separate=adaptive_separate,
        adaptive_scope=adaptive_scope,
        use_layer_gate=use_layer_gate,
        layer_gate_budget=layer_gate_budget,
        layer_gate_hidden=layer_gate_hidden,
        use_layer_scale=use_layer_scale,
        layer_scale_init=layer_scale_init,
        use_adapter_conv=use_adapter_conv,
        use_attn_lora=use_attn_lora,
        attn_lora_rank=attn_lora_rank,
        use_external_adapter=use_external_adapter,
        use_internal_adapter=use_internal_adapter,
        use_adapter_skip=use_adapter_skip,
        adapter_skip_uniform=adapter_skip_uniform,
        curve_mode=curve_mode,
        adapter_use_feat=adapter_use_feat,
        adapter_feat_kind=adapter_feat_kind,
    )


def build_sam_vit_b(checkpoint=None, use_adapter=False, adapter_dim_ratio=0.1):
    return _build_sam(
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
        checkpoint=checkpoint,
        use_adapter=use_adapter,
        adapter_dim_ratio=adapter_dim_ratio,
    )


sam_model_registry = {
    "default": build_sam_vit_h,
    "vit_h": build_sam_vit_h,
    "vit_l": build_sam_vit_l,
    "vit_b": build_sam_vit_b,
}


def _build_sam(
    encoder_embed_dim,
    encoder_depth,
    encoder_num_heads,
    encoder_global_attn_indexes,
    checkpoint=None,
    use_adapter=False,
    adapter_dim_ratio=0.1,
    use_detail=True,
    use_curve_heads=True,
    use_sdf=True,
    use_ibn=True,
    max_radius=16.0,
    detach_aux=True,
    learn_tau=False,
    use_adaptive_scale=False,
    adaptive_hidden=32,
    adaptive_span=1.0,
    adaptive_mode="scale",
    adaptive_separate=True,
    adaptive_scope="both",
    use_layer_gate=False,
    layer_gate_budget=0.5,
    layer_gate_hidden=32,
    use_layer_scale=False,
    layer_scale_init=0.1,
    use_adapter_conv=False,
    use_attn_lora=False,
    attn_lora_rank=32,
    use_external_adapter=True,
    use_internal_adapter=True,
    use_adapter_skip=True,
    adapter_skip_uniform=False,
    curve_mode="integrated",
    adapter_use_feat=True,
    adapter_feat_kind="src",
):
    prompt_embed_dim = 256
    image_size = 1024
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
            use_adapter=use_adapter and use_external_adapter,
            use_internal_adapter=use_adapter and use_internal_adapter,
            adapter_dim_ratio=adapter_dim_ratio,
            use_adaptive_scale=use_adaptive_scale,
            adaptive_hidden=adaptive_hidden,
            adaptive_span=adaptive_span,
            adaptive_mode=adaptive_mode,
            adaptive_separate=adaptive_separate,
            adaptive_scope=adaptive_scope,
            use_layer_gate=use_layer_gate,
            layer_gate_budget=layer_gate_budget,
            layer_gate_hidden=layer_gate_hidden,
            use_layer_scale=use_layer_scale,
            layer_scale_init=layer_scale_init,
            use_adapter_conv=use_adapter_conv,
            use_attn_lora=use_attn_lora,
            attn_lora_rank=attn_lora_rank,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            use_adapter_skip=use_adapter and use_external_adapter and use_adapter_skip,
            adapter_skip_uniform=adapter_skip_uniform,
            adapter_embed_dim=encoder_embed_dim,
            curve_mode=curve_mode,
            adapter_use_feat=adapter_use_feat,
            adapter_feat_kind=adapter_feat_kind,
            use_detail=use_detail,
            use_curve_heads=use_curve_heads,
            use_sdf=use_sdf,
            use_ibn=use_ibn,
            max_radius=max_radius,
            detach_aux=detach_aux,
            learn_tau=learn_tau,
        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )
    sam.eval()
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            state_dict = torch.load(f)
        sam.load_state_dict(state_dict, strict=False)
    return sam
