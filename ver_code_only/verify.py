"""Check paper dimensions, differentiable heads, MS, Kalman and optional source equivalence."""
import argparse
import importlib.util
import torch
from model import FrozenBackbone, VisualHeads, PaperMemory, CovarianceKalman, mean_shift


def check(reference_model=None, reference_checkpoint=None):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    visual = VisualHeads()
    assert visual.uav[0].in_features == visual.satellite[0].in_features == 576
    assert visual.uav[2].out_features == visual.satellite[2].out_features == 512
    assert FrozenBackbone()(torch.rand(1, 3, 256, 256)).shape == (1, 576)
    memory = PaperMemory()
    assert [p[0].in_features for p in memory.projectors] == [512, 512, 512, 512, 2, 5]
    assert memory.gru.input_size == 768 and memory.gru.hidden_size == 256
    assert [getattr(memory, k)[-1].out_features for k in
            ['correction', 'variance', 'motion', 'heading']] == [2, 2, 4, 1]
    inputs = [torch.randn(2, 512) for _ in range(4)] + [torch.randn(2, 2), torch.randn(2, 5)]
    hidden = torch.randn(2, 256)
    if reference_checkpoint:
        memory.load_state_dict(torch.load(reference_checkpoint, map_location='cpu')['memory'])
    result = memory(*inputs, hidden)
    assert result['previous5'].shape == (2, 5) and bool((result['variance'] > 0).all())
    loss = sum(result[k].square().mean() for k in ['measurement', 'variance', 'motion', 'heading'])
    loss.backward()
    assert all(float(p[0].weight.grad.norm()) > 0 for p in memory.projectors)
    assert bool((memory.projectors[5][0].weight.grad.norm(dim=0) > 0).all())
    assert all(float(getattr(memory, k)[-1].weight.grad.norm()) > 0
               for k in ['correction', 'variance', 'motion', 'heading'])
    kf = CovarianceKalman('cpu')
    state, covariance = torch.randn(4), torch.eye(4) * 2
    step, velocity = torch.randn(2), torch.randn(2)
    predicted, prior = kf.predict(state, covariance, step, velocity)
    measurement, variance = torch.randn(2), torch.tensor([2., 3.])
    posterior, updated, gain = kf.update(predicted, prior, measurement, variance)
    assert bool(torch.linalg.eigvalsh(updated).min() > 0)
    assert torch.allclose(updated, updated.T, atol=1e-6) and float(gain.norm()) > 0
    centers, probability, seed = torch.randn(2, 25, 2), torch.randn(2, 25).softmax(-1), torch.randn(2, 2)
    decoded = mean_shift(centers, probability, seed)
    assert bool(torch.isfinite(decoded).all())
    if reference_model:
        spec = importlib.util.spec_from_file_location('original_model', reference_model)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = module.PaperMemory()
        original.load_state_dict(memory.state_dict())
        expected = original(*inputs, hidden)
        assert memory.state_dict().keys() == original.state_dict().keys()
        for key in result:
            assert torch.equal(result[key], expected[key]), key
        assert torch.equal(decoded, module.mean_shift(centers, probability, seed))
        original_kf = module.CovarianceKalman('cpu')
        expected_pred, expected_prior = original_kf.predict(state, covariance, step, velocity)
        assert torch.equal(predicted, expected_pred) and torch.equal(prior, expected_prior)
        original_update = original_kf.update(expected_pred, expected_prior, measurement, variance)
        assert all(torch.equal(x, y) for x, y in zip((posterior, updated, gain), original_update))
        if reference_checkpoint:
            payload = torch.load(reference_checkpoint, map_location='cpu')
            ours_backbone = FrozenBackbone(reference_checkpoint)
            theirs_backbone = module.FrozenBackbone()
            theirs_backbone.network.load_state_dict(payload['backbone'])
            images = torch.rand(2, 3, 256, 256)
            assert torch.equal(ours_backbone(images), theirs_backbone(images))
            theirs_visual = module.VisualHeads()
            city = sorted(payload['visual'])[0]
            visual.load_state_dict(payload['visual'][city])
            theirs_visual.load_state_dict(payload['visual'][city])
            features = torch.randn(2, 576)
            assert torch.equal(visual.encode_uav(features), theirs_visual.encode_uav(features))
            assert torch.equal(visual.encode_sat(features), theirs_visual.encode_sat(features))
    print('PASS: shared576/two512/six128/GRU768->256/heads2,2,4,1/previous5/MS/Kalman')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-model')
    parser.add_argument('--reference-checkpoint')
    args = parser.parse_args()
    check(args.reference_model, args.reference_checkpoint)
