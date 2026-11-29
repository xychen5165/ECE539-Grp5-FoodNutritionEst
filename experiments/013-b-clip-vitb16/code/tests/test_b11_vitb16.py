"""Check B11 patch grid/parameter subset and B6-matched initial head."""
import hashlib
import os
from pathlib import Path
import unittest
import numpy as np
import open_clip
import torch
from B_nutrition_estimation.train_vitb16_clip import B11Model,selected_visual_parameters,build_seeded_model,parameter_fingerprint
from B_nutrition_estimation.train_two_block_clip import B6Model


class B11Tests(unittest.TestCase):
    def test_patch_grid_and_exact_b6_parameter_subset(self):
        clip=open_clip.create_model('ViT-B-16',pretrained=None)
        visual=clip.visual;self.assertEqual(visual.conv1.kernel_size,(16,16))
        self.assertEqual(tuple(visual.positional_embedding.shape),(197,768))
        self.assertEqual(tuple(visual.proj.shape),(768,512))
        self.assertEqual(sum(p.numel() for p in visual.parameters()),86192640)
        selected=selected_visual_parameters(visual)
        self.assertEqual(sum(p.numel() for _,p in selected),14570496)
        names=[n for n,_ in selected]
        self.assertFalse(any(n.startswith('transformer.resblocks.9.') for n in names))
        for b in (10,11):self.assertTrue(any(n.startswith(f'transformer.resblocks.{b}.') for n in names))
        model=B11Model(visual,np.zeros(512,np.float32),np.ones(512,np.float32),np.zeros(512,np.float32),np.ones(512,np.float32))
        self.assertEqual(sum(p.numel() for p in model.head_parameters()),66309)
        model.set_clip_trainable(True)
        self.assertEqual({n for n,p in visual.named_parameters() if p.requires_grad},set(names))

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get('B11_CLIP_CACHE'),'B11 CUDA/cache preflight')
    def test_initial_head_matches_frozen_b6_recipe_and_encoder_outputs_512(self):
        seed=539;z=np.zeros(512,np.float32);o=np.ones(512,np.float32)
        clip,model,preprocess,digest=build_seeded_model(seed,z,o,z,o,Path(os.environ['B11_CLIP_CACHE']),Path(os.environ['B11_REFERENCE_CACHE']))
        torch.manual_seed(seed)
        ref,_,p32=open_clip.create_model_and_transforms('ViT-B-32',pretrained='openai',cache_dir=os.environ['B11_REFERENCE_CACHE'])
        for p in ref.parameters():p.requires_grad=False
        expected=B6Model(ref.visual,z,o,z,o)
        prefixes=('original_branch.','crop_branch.','output.')
        expected_head=[(n,p) for n,p in expected.named_parameters() if n.startswith(prefixes)]
        self.assertEqual(digest,parameter_fingerprint(expected_head))
        for n,p in model.named_parameters():
            if n.startswith(prefixes):torch.testing.assert_close(p.cpu(),dict(expected.named_parameters())[n],rtol=0,atol=0)
        self.assertEqual(str(preprocess),str(p32))
        model.eval()
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
            values=clip.visual(torch.zeros(1,3,224,224,device='cuda'))
        self.assertEqual(tuple(values.shape),(1,512));self.assertTrue(torch.isfinite(values).all())
        del model,clip,ref,expected;torch.cuda.empty_cache()


if __name__=='__main__':unittest.main()
