import unittest
import numpy as np
import torch
from torch import nn
from B_nutrition_estimation.train_gated_residual import GatedResidual
from B_nutrition_estimation.train_log_huber import (GatedLogModel,fit_log_targets,encode_targets,
    physical_predictions,scaled_huber_loss,energy_consistency_loss,training_loss)


class TargetLossTests(unittest.TestCase):
    def test_train_log_statistics_and_round_trip_include_zero(self):
        train=np.array([[0,1,2,3,4],[2,3,0,4,5],[100,200,300,10,20]],dtype=np.float64)
        mean,std=fit_log_targets(train)
        np.testing.assert_allclose(mean,np.log1p(train).mean(0),rtol=1e-6)
        np.testing.assert_allclose(std,np.log1p(train).std(0)+1e-6,rtol=1e-6)
        z=torch.tensor(encode_targets(train,mean,std),dtype=torch.float32)
        restored=physical_predictions(z,torch.tensor(mean),torch.tensor(std)).numpy()
        np.testing.assert_allclose(restored,train,rtol=1e-5,atol=1e-4)
        encode_targets(np.full((2,5),1e6),mean,std)
        m2,s2=fit_log_targets(train)
        np.testing.assert_array_equal(mean,m2);np.testing.assert_array_equal(std,s2)

    def test_huber_hand_calculation(self):
        prediction=torch.tensor([.5,2.],requires_grad=True)
        loss=scaled_huber_loss(prediction,torch.zeros(2))
        self.assertAlmostEqual(float(loss),(.125+1.5)/2)
        loss.backward();self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_linear_output_inverse_and_same_gated_parameters(self):
        torch.manual_seed(539);base=GatedResidual()
        torch.manual_seed(539);model=GatedLogModel()
        self.assertIsInstance(model.output,nn.Linear)
        self.assertEqual(sum(p.numel() for p in model.parameters()),74565)
        torch.testing.assert_close(base.output[0].weight,model.output.weight)
        torch.testing.assert_close(base.gate.weight,model.gate.weight)
        with torch.no_grad():model.output.weight.zero_();model.output.bias.fill_(-100.)
        raw=model(torch.randn(3,512),torch.randn(3,512))
        self.assertEqual(tuple(raw.shape),(3,5));self.assertTrue((raw<0).all())
        physical=physical_predictions(raw,torch.zeros(5),torch.ones(5))
        self.assertTrue(torch.isfinite(physical).all() and (physical==0).all())

    def test_consistency_formula_gradient_and_no_energy_replacement(self):
        consistent=torch.tensor([[100.,170.,10.,10.,10.]])
        self.assertEqual(float(energy_consistency_loss(consistent)),0.)
        x=torch.tensor([[100.,340.,10.,10.,10.]],requires_grad=True);before=x.detach().clone()
        loss=energy_consistency_loss(x);self.assertGreater(float(loss),0.)
        loss.backward();torch.testing.assert_close(x.detach(),before)
        self.assertEqual(float(x.grad[0,0]),0.)
        self.assertTrue(torch.isfinite(x.grad).all() and (x.grad[0,1:].abs()>0).all())

    def test_only_b10_adds_fixed_penalty(self):
        z=torch.zeros(2,5,requires_grad=True);truth=torch.ones(2,5)
        mean=torch.log1p(torch.tensor([100.,340.,10.,10.,10.]));std=torch.ones(5)
        total9,huber9,penalty9=training_loss('B9',z,truth,mean,std)
        total10,huber10,penalty10=training_loss('B10',z,truth,mean,std)
        torch.testing.assert_close(total9,huber9);self.assertEqual(float(penalty9),0.)
        torch.testing.assert_close(huber9,huber10)
        torch.testing.assert_close(total10,huber10+.1*penalty10)
        self.assertGreater(float(penalty10),0.)


if __name__=='__main__':unittest.main()
