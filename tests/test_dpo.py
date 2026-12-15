import math

import torch

from posttrain.dpo import dpo_loss, sequence_logprob


def test_sequence_logprob_hand_case():
    # B=1, T=3, V=2. Probabilities chosen so logs are easy to verify by hand.
    probs = torch.tensor([[[0.75, 0.25],
                           [0.40, 0.60],
                           [0.90, 0.10]]])
    logits = torch.log(probs)
    labels = torch.tensor([[-100, 0, 1]])
    # Shifted scoring: logits at t predict labels[t+1].
    #   t=0 scores labels[1]=0 -> log 0.75
    #   t=1 scores labels[2]=1 -> log 0.60
    # (logits at t=2 score nothing; labels[0] is never scored.)
    expected = math.log(0.75) + math.log(0.60)
    out = sequence_logprob(logits, labels)
    assert out.shape == (1,)
    assert abs(out.item() - expected) < 1e-5


def test_sequence_logprob_ignores_masked_positions():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    labels = torch.full((2, 5), -100)
    out = sequence_logprob(logits, labels)
    assert torch.allclose(out, torch.zeros(2)), "all-masked sequence sums to 0"

    # masking a position removes exactly its term
    labels2 = torch.full((1, 4), -100)
    labels2[0, 2] = 3
    logits2 = torch.randn(1, 4, 7)
    lp = sequence_logprob(logits2, labels2)
    expected = torch.log_softmax(logits2[0, 1], dim=-1)[3]
    assert torch.allclose(lp[0], expected, atol=1e-5)


def test_dpo_loss_is_ln2_when_policy_equals_ref():
    chosen = torch.tensor([-12.0, -7.5])
    rejected = torch.tensor([-14.0, -9.0])
    loss, cr, rr = dpo_loss(chosen, rejected, chosen, rejected, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6
    assert torch.allclose(cr, torch.zeros(2))
    assert torch.allclose(rr, torch.zeros(2))


def test_dpo_loss_falls_when_chosen_improves():
    ref_c = torch.tensor([-10.0])
    ref_r = torch.tensor([-11.0])
    base, _, _ = dpo_loss(ref_c, ref_r, ref_c, ref_r, beta=0.1)
    better, _, _ = dpo_loss(ref_c + 2.0, ref_r, ref_c, ref_r, beta=0.1)
    worse, _, _ = dpo_loss(ref_c - 2.0, ref_r, ref_c, ref_r, beta=0.1)
    assert better.item() < base.item() < worse.item()


def test_dpo_rewards_are_detached_diagnostics():
    pc = torch.tensor([-9.0], requires_grad=True)
    pr = torch.tensor([-12.0], requires_grad=True)
    loss, cr, rr = dpo_loss(pc, pr, torch.tensor([-10.0]), torch.tensor([-11.0]), beta=0.1)
    assert not cr.requires_grad and not rr.requires_grad
    # rewards are beta * (policy - ref)
    assert abs(cr.item() - 0.1 * 1.0) < 1e-6
    assert abs(rr.item() - 0.1 * -1.0) < 1e-6
    # the loss itself backprops into the policy logps
    loss.backward()
    assert pc.grad is not None and pr.grad is not None
    assert pc.grad.abs().sum() > 0


def test_dpo_beta_sharpens():
    # Policy already prefers chosen more than ref does: bigger beta -> lower loss.
    pc, pr = torch.tensor([-9.0]), torch.tensor([-12.0])
    rc, rr_ = torch.tensor([-10.0]), torch.tensor([-11.0])
    low, _, _ = dpo_loss(pc, pr, rc, rr_, beta=0.1)
    high, _, _ = dpo_loss(pc, pr, rc, rr_, beta=1.0)
    assert high.item() < low.item()
