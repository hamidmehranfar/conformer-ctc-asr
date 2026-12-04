import unittest

import pandas as pd

from data_selection import select_indices


class DataSelectionTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"duration_s": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})

    def test_random_is_reproducible(self):
        a = select_indices(self.df, "random", 0.5, seed=7)
        b = select_indices(self.df, "random", 0.5, seed=7)
        self.assertListEqual(a.tolist(), b.tolist())
        self.assertEqual(len(a), 3)

    def test_shortest(self):
        selected = select_indices(self.df, "audio_length", 0.5, length_mode="shortest")
        self.assertListEqual(selected.tolist(), [0, 1, 2])

    def test_longest(self):
        selected = select_indices(self.df, "audio_length", 0.5, length_mode="longest")
        self.assertListEqual(selected.tolist(), [3, 4, 5])


if __name__ == "__main__":
    unittest.main()
