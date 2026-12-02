"""Cover native BC1HW layouts, including patch-1 and patch-2 image tokens."""

import pytest
import torch

from unituner.models.catalog import ModelFamily
from unituner.models.components.conditioning import Caption
from unituner.models.components.restoration_pixelhead import build_pixelhead, restoration_features
from unituner.models.krea2.conditioning import Krea2TextFeatures
from unituner.models.krea2.config.model import Krea2Config
from unituner.models.krea2.restoration import restore_latents as restore_krea2
from unituner.models.krea2.transformer import Krea2Transformer
from unituner.models.qwen_image.config.model import QwenImageConfig
from unituner.models.qwen_image.restoration import restore_latents as restore_qwen
from unituner.models.qwen_image.transformer import QwenImageTransformer
from unituner.models.qwen_image_2_1.config.model import QwenImage21Config
from unituner.models.qwen_image_2_1.restoration import restore_latents as restore_qwen21
from unituner.models.qwen_image_2_1.transformer import QwenImage21Transformer


@pytest.mark.parametrize("family", [ModelFamily.QWEN_IMAGE, ModelFamily.QWEN_IMAGE_2_1, ModelFamily.KREA2])
def test_native_video_vae_latent_layout(family):
    caption = Caption(torch.randn(1, 5, 16), lengths=(5,))
    if family == ModelFamily.QWEN_IMAGE:
        model = QwenImageTransformer(
            QwenImageConfig(
                in_channels=64,
                out_channels=16,
                num_layers=1,
                joint_attention_dim=16,
                attention_head_dim=16,
                num_attention_heads=2,
                axes_dims_rope=(4, 6, 6),
            )
        )
        latent = torch.randn(1, 16, 1, 4, 6)
        expected = restore_qwen(model, latent, caption, sigma=0.121)
        factor = 8
    elif family == ModelFamily.QWEN_IMAGE_2_1:
        model = QwenImage21Transformer(
            QwenImage21Config(
                num_layers=1,
                context_in_dim=16,
                attention_head_dim=16,
                num_attention_heads=2,
                axes_dims_rope=(4, 6, 6),
            )
        )
        latent = torch.randn(1, 64, 1, 2, 3)
        expected = restore_qwen21(model, latent, caption, sigma=0.121)
        factor = 16
    else:
        model = Krea2Transformer(
            Krea2Config(
                hidden_size=64,
                timestep_dim=16,
                text_dim=16,
                num_heads=4,
                num_kv_heads=2,
                mlp_multiplier=2,
                num_layers=1,
                text_layers=2,
                text_heads=2,
                text_kv_heads=1,
            )
        )
        latent = torch.randn(1, 16, 1, 4, 6)
        caption = Krea2TextFeatures(torch.randn(1, 5, 2, 16), (5,))
        expected = restore_krea2(model, latent, caption, sigma=0.121)
        factor = 8
    features, restored = restoration_features(model, latent, caption, sigma=0.121)
    torch.testing.assert_close(restored, expected.squeeze(2))
    assert features.shape[-2:] == (2, 3)
    head = build_pixelhead(model, family, factor)
    assert head.token_projection.out_channels == 1024
    assert head.rgb.in_channels == 512 and head.rgb.out_channels == 192
    pixels = torch.rand(1, 3, 32, 48)
    output = head(pixels, features, restored)
    assert output.shape == pixels.shape
    output.square().mean().backward()
    assert head.feature_up[0].weight.grad is not None
    assert any(parameter.grad is not None for parameter in model.parameters())
