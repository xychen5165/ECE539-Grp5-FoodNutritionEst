"""CPU parity and review checks; no downloads or trained weights."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from B_nutrition_estimation import b18_runtime as runtime


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 512)

    def forward(self, x):
        return self.projection(x.mean(dim=(-2, -1)))


def preprocess(image):
    return torch.from_numpy(np.array(image.resize((4, 4)), dtype=np.float32)).permute(2, 0, 1) / 255


class B18RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(539)
        self.model = runtime.B18Model(TinyVisual(), torch.rand(191, 4), torch.tensor([200., 500., 30., 50., 20.])).eval()
        self.vocab = [f"food {i}" for i in range(191)]
        self.vocab[190] = "olive oil"
        self.photo = Image.new("RGB", (8, 6), (123, 90, 45))

    def test_model_matches_frozen_notebook(self):
        nb = json.loads((Path(__file__).resolve().parents[1] / "final/Final_results_with_Pipeline_demo.ipynb").read_text())
        source = "".join(nb["cells"][0]["source"])
        names = {"B11Branches", "B18CompositionOutput", "B18Model"}
        tree = ast.parse(source)
        definitions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names], type_ignores=[])
        namespace = {"torch": torch, "nn": nn}
        exec(compile(definitions, "frozen_notebook", "exec"), namespace)
        reference = namespace["B18Model"](TinyVisual(), torch.rand(191, 4), torch.ones(5)).eval()
        reference.load_state_dict(self.model.state_dict(), strict=True)
        original, crop = torch.rand(2, 3, 4, 4), torch.rand(2, 3, 4, 4)
        allowed = torch.rand(2, 191) > .5
        with torch.inference_mode():
            torch.testing.assert_close(self.model(original, crop, allowed), reference(original, crop, allowed), rtol=0, atol=0)

    def test_additions_keep_mass_and_reallocate_only_allowed_foods(self):
        with torch.no_grad():
            self.model.head.presence.weight.zero_()
            self.model.head.presence.bias.fill_(-10)
            self.model.head.presence.bias[0] = 10
        result = runtime.predict_reviewed(self.model, preprocess, self.photo, self.photo, self.vocab, ["food 1", 2])
        self.assertEqual(result["auto_proposals"], ["food 0"])
        self.assertEqual(result["manual_additions"], ["food 1"])
        self.assertEqual(result["before_review"]["mass_g"], result["prediction"]["mass_g"])
        grams = result["ingredient_grams"]
        self.assertAlmostEqual(sum(grams.values()), result["prediction"]["mass_g"], places=4)
        self.assertTrue(all(grams[name] == 0 for name in self.vocab[2:190]))
        expected = torch.tensor(list(grams.values())) @ self.model.head.per_gram
        torch.testing.assert_close(torch.tensor([result["prediction"][k] for k in runtime.TARGETS[1:]]), expected)

    def test_confirm_empty_review_keeps_b18(self):
        loaded = (self.model, preprocess, {"ingredients": self.vocab})
        for review in ([], ""):
            result = runtime.predict_meal(self.photo, self.photo, review=review, b18=loaded)
            self.assertFalse(result["used_b11_fallback"])
            self.assertFalse(result["food_review_skipped"])

    def test_skip_matches_notebook_b11_formula(self):
        model = runtime.B11Branches(TinyVisual()).eval()
        scale = torch.tensor([200., 500., 30., 50., 20.])
        tensor = preprocess(runtime.pad_to_square(self.photo))[None]
        with torch.inference_mode():
            expected = model.predict_from_fused(model.encode_fused_128(tensor, tensor))[0].float().clamp(min=0) * scale
        for review in (None, "/skip", " /SKIP "):
            result = runtime.predict_meal(self.photo, self.photo, review=review, b11=(model, preprocess, scale))
            self.assertTrue(result["used_b11_fallback"])
            self.assertIsNone(result["ingredient_grams"])
            torch.testing.assert_close(torch.tensor(list(result["prediction"].values())), expected, rtol=0, atol=0)

    def test_skip_missing_b11_does_not_silently_use_b18(self):
        with self.assertRaises(FileNotFoundError):
            runtime.predict_meal(self.photo, self.photo, review="/skip",
                                 b18=(self.model, preprocess, {"ingredients": self.vocab}))

    def test_unknown_food_rejected(self):
        with self.assertRaises(ValueError):
            runtime.predict_reviewed(self.model, preprocess, self.photo, self.photo, self.vocab, ["unknown"])


if __name__ == "__main__":
    unittest.main()
