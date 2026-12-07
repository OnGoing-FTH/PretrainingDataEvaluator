import numpy as np
import torch

from src.features.dinov2_extractor import DinoV2Extractor, DinoV2Settings


def test_local_checkpoint_loads_backbone_only(tmp_path):
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    config = Dinov2WithRegistersConfig(image_size=14, patch_size=14, num_hidden_layers=1, hidden_size=16,
                                       intermediate_size=32, num_attention_heads=4,
                                       num_register_tokens=2, out_features=['stage1'])
    model = Dinov2WithRegistersModel(config)
    state = {'backbone.' + k: v for k, v in model.state_dict().items()}
    state['decode_head.fake'] = torch.ones(1)
    path = tmp_path / 'weights.pt'
    torch.save({'backbone_config': config.to_dict(), 'model': state}, path)
    extractor = DinoV2Extractor(DinoV2Settings(input_size=14, device='cpu', weights_path=str(path)))
    assert extractor.weights_path == path.resolve()
    assert extractor.describe()['weights_scope'] == 'backbone_only'
    cls, patches = extractor.embed_bgr_images_with_patches([np.zeros((14, 14, 3), dtype=np.uint8)])
    assert cls.shape == (1, 16)
    assert patches.shape == (1, 1, 1, 16)
