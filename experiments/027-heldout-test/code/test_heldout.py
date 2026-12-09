"""Small synthetic guards for held-out integrity and the fixed review policy."""
import unittest
import numpy as np
from common import automatic_masks, full_masks, check_disjoint, group_interval
from prepare_inputs import crop_box, build_lists


class HeldoutGuards(unittest.TestCase):
    def test_crop_uses_exclusive_edge_and_ceiling_padding(self):
        mask = np.zeros((10, 12), dtype=bool)
        mask[2:6, 3:7] = True
        self.assertEqual(crop_box(mask), ([2, 1, 8, 7], False))

    def test_empty_and_full_masks_retain_the_dish(self):
        for value in (False, True):
            self.assertEqual(crop_box(np.full((10, 12), value)), ([0, 0, 12, 10], True))

    def test_shared_plate_is_rejected_even_with_different_dish_ids(self):
        with self.assertRaises(ValueError):
            check_disjoint({'train': [{'dish_id': 'a', 'plate_group': 'plate1'}],
                            'test': [{'dish_id': 'b', 'plate_group': 'plate1'}]})

    def test_add_only_review_retains_a_wrong_proposal(self):
        probability = np.array([[.9, .1, .01]])
        own = np.array([[False, True, False]])
        hidden = np.array([False, False, True])
        auto, adds = automatic_masks(probability, np.ones_like(own), own, hidden)
        np.testing.assert_array_equal(auto, [[True, False, True]])
        np.testing.assert_array_equal(adds, [[True, True, True]])

    def test_full_vocabulary_fallback_excludes_hidden_top_score(self):
        probability = np.array([[.02, .08, .99]])
        own = np.zeros((1, 3), dtype=bool)
        auto, _ = full_masks(probability, own, np.array([False, False, True]))
        np.testing.assert_array_equal(auto, [[False, True, True]])

    def test_unsupported_test_ingredients_do_not_expand_vocabulary(self):
        vocab = ['food' + str(i) for i in range(70)]
        dishes = {'train': [('food0', 10.)], 'test': [('food1', 5.), ('unseen', 99.)]}
        rows = build_lists([{'dish_id': 'train'}], [{'dish_id': 'test'}], dishes, vocab)
        self.assertEqual(len(vocab), 70)
        self.assertEqual(rows[0]['gt_ingredient_ids'], [1])
        self.assertEqual(len(rows[0]['menu_ingredient_ids']), 65)
        self.assertIn(1, rows[0]['menu_ingredient_ids'])
        self.assertEqual(rows[0]['unsupported_ingredients'], [{'name': 'unseen', 'grams': 99.}])

    def test_paired_identical_predictions_have_zero_interval(self):
        result = group_interval([0., 0., 0.], ['a', 'a', 'b'])
        self.assertEqual(result['ci95'], [0., 0.])
        self.assertEqual(result['n_plate_groups'], 2)


if __name__ == '__main__':
    unittest.main()
