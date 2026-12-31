"""Streaming CTC regressions without an acoustic model or microphone."""

import math
import unittest

import torch

from wekws.bin.stream_kws_ctc import KeyWordSpotter


def make_spotter():
    spotter = KeyWordSpotter.__new__(KeyWordSpotter)
    torch.nn.Module.__init__(spotter)
    spotter.reset_all()
    spotter.keywords_idxset = {0, 1, 2}
    spotter.keywords_token = {'wake': {'token_id': (1, 2)}}
    spotter.path_beam = 5
    spotter.score_beam = 3
    spotter.min_frames = 1
    spotter.max_frames = 100
    spotter.interval_frames = 10
    spotter.threshold = 0.5
    spotter.resolution = 0.01
    return spotter


class StreamingCTCTest(unittest.TestCase):

    def test_wake_after_long_blank_run(self):
        blank = torch.tensor([0.8, 0.0, 0.0, 0.2])
        first = torch.tensor([0.0, 0.9, 0.0, 0.1])
        last = torch.tensor([0.0, 0.0, 0.8, 0.2])
        for count in (0, 128, 4096):
            with self.subTest(blank_frames=count):
                spotter = make_spotter()
                for t in range(count):
                    spotter.decode_keywords(t, blank)
                spotter.total_frames = count
                for t, prob in enumerate([first, first, last]):
                    spotter.decode_keywords(t, prob)
                    spotter.execute_detection(t)
                self.assertEqual(spotter.result['keyword'], 'wake')
                self.assertAlmostEqual(spotter.result['start'], count * 0.01)
                self.assertAlmostEqual(spotter.result['end'], (count + 2) * 0.01)
                self.assertAlmostEqual(spotter.result['score'],
                                       math.sqrt(0.9 * 0.8))

    def test_keyword_can_end_at_the_last_token_of_a_longer_path(self):
        spotter = make_spotter()
        for t, token in enumerate([2, 1, 2]):
            spotter.decode_keywords(t, torch.eye(4)[token])
            spotter.execute_detection(t)
        self.assertEqual(spotter.result['keyword'], 'wake')
        self.assertEqual(spotter.result['start'], 0.01)
        self.assertEqual(spotter.result['end'], 0.02)

    def test_blank_separates_repeated_tokens(self):
        spotter = make_spotter()
        for t, token in enumerate([1, 1, 0, 1]):
            spotter.decode_keywords(t, torch.eye(4)[token])
        self.assertEqual(spotter.cur_hyps[0][0], (1, 1))

    def test_empty_beam_recovers_without_rewinding_stream(self):
        spotter = make_spotter()
        spotter.total_frames = 500
        spotter.last_active_pos = 200
        spotter.cur_hyps = []
        spotter.decode_keywords(0, torch.eye(4)[0])
        for t, token in enumerate([1, 2], 1):
            spotter.decode_keywords(t, torch.eye(4)[token])
            spotter.execute_detection(t)
        self.assertEqual(spotter.result['keyword'], 'wake')
        self.assertAlmostEqual(spotter.result['start'], 5.01)
        self.assertAlmostEqual(spotter.result['end'], 5.02)

    def test_relative_path_weights_survive_rescaling(self):
        spotter = make_spotter()
        spotter.decode_keywords(0, torch.tensor([0.6, 0.3, 0.1, 0.0]))
        spotter.decode_keywords(1, torch.tensor([0.5, 0.3, 0.2, 0.0]))
        mass = {p: pb + pnb for p, (pb, pnb, _) in spotter.cur_hyps}
        self.assertAlmostEqual(mass[(1,)] / mass[()], 0.42 / 0.30)
        self.assertAlmostEqual(mass[(1, 2)] / mass[()], 0.06 / 0.30)
