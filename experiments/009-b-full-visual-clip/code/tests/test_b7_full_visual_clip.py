"""Full-visual selection, shared views, warmup, frozen text and reload checks."""
import unittest
import numpy as np
import open_clip
import torch
from torch import nn
from B_nutrition_estimation.train_full_visual_clip import B7Model, selected_visual_parameters
from test_b6_two_block_clip import SmallVisual


class B7Tests(unittest.TestCase):
    def test_exact_real_visual_selection_and_text_exclusion(self):
        base = open_clip.create_model('ViT-B-32', pretrained=None)
        for p in base.parameters():
            p.requires_grad = False
        selected = selected_visual_parameters(base.visual)
        self.assertEqual(sum(p.numel() for _,p in selected),87849216)
        self.assertEqual([n for n,_ in selected],[n for n,_ in base.visual.named_parameters()])
        names = dict(selected)
        for name in ('conv1.weight','class_embedding','positional_embedding','ln_pre.weight','proj'):
            self.assertIn(name,names)
        model = B7Model(base.visual,np.zeros(512,np.float32),np.ones(512,np.float32),
                        np.zeros(512,np.float32),np.ones(512,np.float32))
        self.assertIs(model.visual,base.visual)
        self.assertFalse(any(p.requires_grad for p in model.visual.parameters()))
        model.set_clip_trainable(True)
        self.assertTrue(all(p.requires_grad for p in model.visual.parameters()))
        self.assertTrue(all(not p.requires_grad for n,p in base.named_parameters() if not n.startswith('visual.')))
        opt_params=list(model.head_parameters())+[p for _,p in selected]
        self.assertEqual(len({id(p) for p in opt_params}),len(opt_params))
        text_ids={id(p) for n,p in base.named_parameters() if not n.startswith('visual.')}
        self.assertFalse(text_ids.intersection(id(p) for p in opt_params))

    def test_warmup_update_shared_encoder_and_reload(self):
        torch.manual_seed(539)
        visual=SmallVisual()
        model=B7Model(visual,np.zeros(512,np.float32),np.ones(512,np.float32),
                      np.zeros(512,np.float32),np.ones(512,np.float32))
        before={n:p.detach().clone() for n,p in visual.named_parameters()}
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        original,crop=torch.randn(3,4),torch.randn(3,4)
        model(original,crop,False).mean().backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
        for n,p in visual.named_parameters():
            self.assertTrue(torch.equal(before[n],p),n)
        model.set_clip_trainable(True)
        calls=[]
        hook=visual.register_forward_hook(lambda *args:calls.append(True))
        out=model(original,crop,True)
        hook.remove()
        self.assertEqual(len(calls),2)
        self.assertEqual(tuple(out.shape),(3,5))
        self.assertTrue(torch.isfinite(out).all() and (out>=0).all())
        out.mean().backward(); optimizer.step()
        for i in range(12):
            self.assertTrue(any(not torch.equal(before[n],p) for n,p in visual.named_parameters()
                                if n.startswith(f'transformer.resblocks.{i}.')))
        model.eval()
        expected=model(original,crop,True).detach()
        restored=B7Model(SmallVisual(),np.zeros(512,np.float32),np.ones(512,np.float32),
                         np.zeros(512,np.float32),np.ones(512,np.float32))
        restored.load_state_dict(model.state_dict()); restored.eval()
        torch.testing.assert_close(restored(original,crop,True),expected)
        model.set_clip_trainable(False)
        self.assertFalse(any(p.requires_grad for p in visual.parameters()))


if __name__=='__main__':
    unittest.main()
