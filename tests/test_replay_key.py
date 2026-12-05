import unittest
from fxbex.replay import _canonical, _canonical_key


def tensor(shape, stride):
    return {'tensor': {'shape': shape, 'stride': stride, 'dtype': 'torch.float32'}}


class ReplayKey(unittest.TestCase):
    def test_size_one_stride_is_ignored(self):
        recorded, reloaded = tensor([1, 16, 2, 64, 64], [4096, 0, 0, 64, 1]), tensor([1, 16, 2, 64, 64], [0, 0, 0, 64, 1])
        self.assertEqual(_canonical_key(recorded), _canonical_key(reloaded))

    def test_other_axes_still_distinguish_requests(self):
        self.assertNotEqual(_canonical_key(tensor([2, 3], [3, 1])), _canonical_key(tensor([2, 3], [1, 2])))
        self.assertNotEqual(_canonical_key(tensor([1, 3], [3, 1])), _canonical_key(tensor([1, 4], [3, 1])))

    def test_nested_values_and_input_are_not_mutated(self):
        value = {'args': [tensor([1, 2], [2, 1])]}
        self.assertEqual(_canonical(value)['args'][0]['tensor']['stride'], [0, 1])
        self.assertEqual(value['args'][0]['tensor']['stride'], [2, 1])
