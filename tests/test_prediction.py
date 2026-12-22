import torch

from prediction import Decoder, examples, loss, run


def test_loss_is_for_the_next_token():
    torch.set_num_threads(1)
    shifted = run(False)
    broken = run(True)
    assert shifted["mask_max_delta"]["causal"] < 1e-6
    assert shifted["mask_max_delta"]["unmasked"] > 1e-3
    before, _, *_, after = shifted["measurements"]
    assert before["next_train"] == broken["measurements"][0]["next_train"]
    assert after["next_train"] < 0.01
    assert after["next_validation"] > before["next_validation"]
    assert after["top"] == "depends"
    wrong = broken["measurements"][-1]
    assert wrong["objective"] < 0.01 < before["next_train"] < wrong["next_train"]
    assert wrong["top"] == "water"


def test_unequal_microbatches_have_the_same_gradient_as_a_single_sum():
    torch.manual_seed(42)
    vocab, train, _ = examples()
    model = Decoder(len(vocab), train.numel())
    parts = (train[:, :6], train[:, 5:7])
    losses = [loss(model, ids) for ids in parts]
    (sum(losses) / 6).backward()
    expected = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    for ids in parts:
        (loss(model, ids) / 6).backward()
    for p, full in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, full)
