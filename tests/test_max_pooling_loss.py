import torch

from wekws.model.loss import max_pooling_loss


def test_max_pooling_keyword_and_filler():
    logits = torch.tensor([[[0.9, 0.4], [0.8, 0.1], [0.2, 0.2]],
                           [[0.2, 0.1], [0.1, 0.3], [1.0, 1.0]]])
    target = torch.tensor([0, -1])
    lengths = torch.tensor([3, 2])

    loss, acc = max_pooling_loss(logits, target, lengths, min_duration=1)

    # Only the positive keyword excludes the first frame. The filler
    # excludes its last frame for both keywords because it is padding.
    probs = torch.tensor([[0.8, 0.6], [0.8, 0.7]])
    torch.testing.assert_close(loss, -probs.log().sum() / 2)
    assert acc == 1.0


def test_max_pooling_tied_frame_gradients():
    logits = torch.tensor([[[0.75, 0.5], [0.75, 0.5]]], requires_grad=True)
    loss, _ = max_pooling_loss(logits, torch.tensor([0]), torch.tensor([2]))
    loss.backward()

    expected = torch.tensor([[[-2 / 3, 1.0], [-2 / 3, 1.0]]])
    torch.testing.assert_close(logits.grad, expected)


def test_max_pooling_threshold_is_strict():
    logits = torch.full((2, 1, 1), 0.5)
    target = torch.tensor([0, -1])
    lengths = torch.tensor([1, 1])
    _, acc = max_pooling_loss(logits, target, lengths)
    assert acc == 0.0
