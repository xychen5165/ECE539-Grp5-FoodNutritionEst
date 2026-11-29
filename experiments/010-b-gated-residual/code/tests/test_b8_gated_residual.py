"""Check B8's declared gate/residual, frozen-feature contract and saved head."""
import unittest
import numpy as np
import torch
from B_nutrition_estimation.train_gated_residual import GatedResidual
from B_nutrition_estimation.train_input_comparison import standardize


class B8Tests(unittest.TestCase):
    def test_gate_initialization_and_exact_residual_equation(self):
        torch.manual_seed(539);model=GatedResidual()
        self.assertEqual(sum(p.numel() for p in model.parameters()),74565)
        self.assertEqual(sum(p.numel() for p in model.gate.parameters()),8256)
        self.assertTrue(torch.equal(model.gate.weight,torch.zeros_like(model.gate.weight)))
        self.assertTrue(torch.equal(model.gate.bias,torch.full_like(model.gate.bias,-2.)))
        original,crop=torch.randn(3,512),torch.randn(3,512)
        fused,gate=model.fusion(original,crop)
        expected_gate=torch.sigmoid(torch.tensor(-2.)).expand(3,64)
        ho,hc=model.original(original),model.masked(crop)
        torch.testing.assert_close(gate,expected_gate)
        torch.testing.assert_close(fused,torch.cat([ho,ho+expected_gate*hc],dim=1))
        self.assertEqual(tuple(fused.shape),(3,128))
        self.assertFalse(any(n.startswith(('visual.','transformer.','text.')) for n,_ in model.named_parameters()))

    def test_gate_receives_gradient_and_checkpoint_restores_outputs(self):
        torch.manual_seed(539);model=GatedResidual()
        original,crop=torch.randn(4,512),torch.randn(4,512)
        out=model(original,crop)
        self.assertEqual(tuple(out.shape),(4,5))
        self.assertTrue(torch.isfinite(out).all() and (out>=0).all())
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        out.mean().backward()
        self.assertGreater(float(model.gate.weight.grad.abs().sum()),0)
        optimizer.step();model.eval()
        restored=GatedResidual();restored.load_state_dict(model.state_dict());restored.eval()
        torch.testing.assert_close(model(original,crop),restored(original,crop))
        self.assertGreater(float(model.gate.weight.abs().sum()),0)

    def test_dev_changes_cannot_change_training_statistics(self):
        train=np.arange(20,dtype=np.float32).reshape(5,4)
        dev=np.full((2,4),100,dtype=np.float32)
        _,_,mean,std=standardize(train,dev)
        _,_,other_mean,other_std=standardize(train,dev*100)
        np.testing.assert_array_equal(mean,other_mean);np.testing.assert_array_equal(std,other_std)


if __name__=='__main__':unittest.main()
