"""Check units, product gradients, parameter capacity and checkpoint semantics."""
import io,unittest
import numpy as np
import torch
from torch import nn
from B_nutrition_estimation.train_mass_density import B12Model

class MassDensityTests(unittest.TestCase):
    def model(self):
        z=np.zeros(512,np.float32);o=np.ones(512,np.float32)
        model=B12Model(nn.Identity(),z,o,z,o).eval()
        raw=torch.tensor([2.,3.,4.,5.,6.])
        with torch.no_grad():
            model.output[0].weight.zero_();model.output[0].bias.copy_(torch.log(torch.expm1(raw)))
        return model

    def test_physical_units_and_head_capacity(self):
        model=self.model();self.assertEqual(sum(p.numel() for p in model.head_parameters()),66309)
        total,rho=model(torch.zeros(2,512),torch.zeros(2,512),False,return_density=True)
        scale=torch.tensor([200.,300.,20.,30.,10.])
        physical=total*scale
        expected_density=rho*(scale[1:]/scale[0])
        torch.testing.assert_close(physical[:,1:],physical[:,:1]*expected_density)
        torch.testing.assert_close(total[0],torch.tensor([2.,6.,8.,10.,12.]))
        self.assertTrue(torch.all(total>0));self.assertTrue(torch.all(rho>0))

    def test_nutrient_loss_updates_both_mass_and_density_outputs(self):
        model=self.model();total=model(torch.zeros(1,512),torch.zeros(1,512),False)
        total[:,1:].sum().backward();grad=model.output[0].bias.grad
        self.assertGreater(float(grad[0]),0)
        self.assertTrue(torch.all(grad[1:]>0))

    def test_target_conversion_and_checkpoint_roundtrip(self):
        truth=torch.tensor([[100.,200.,10.,20.,5.]])
        scale=torch.tensor([200.,300.,20.,30.,10.]);labels=truth/scale
        rho_truth=labels[:,1:]/labels[:,:1]
        torch.testing.assert_close(rho_truth,(truth[:,1:]/truth[:,:1])/(scale[1:]/scale[0]))
        model=self.model();buf=io.BytesIO();torch.save(model.state_dict(),buf);buf.seek(0)
        restored=self.model();restored.load_state_dict(torch.load(buf,weights_only=True))
        inp=torch.zeros(2,512)
        torch.testing.assert_close(model(inp,inp,False),restored(inp,inp,False),rtol=0,atol=0)

if __name__=='__main__':unittest.main()
