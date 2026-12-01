"""RarmModel.scores with the cached reference keys/values (kv=...) equals the uncached path up to float
rounding, and the HMM / RARM rule make the same decisions from either. Needs a GPU and the RARM weights."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def setup():
    from progress_reward.comparator.rarm import CHECKPOINT, CLIP, DIM, RarmModel

    if not CHECKPOINT.exists():
        pytest.skip("RARM checkpoint not downloaded")
    torch.backends.cuda.matmul.allow_tf32 = True  # as in training
    rng = np.random.default_rng(0)
    model = RarmModel("cuda")
    # a smooth "video": random walk in image space, so neighboring clips look alike
    frames = np.cumsum(rng.normal(0, 6, (120, 64, 64, 3)), 0)
    frames = np.clip(128 + frames, 0, 255).astype(np.uint8).repeat(6, 1).repeat(6, 2)  # 384 px
    with torch.inference_mode():
        tok = model.frames(frames)
        refs = model.clips(tok, list(range(100)))
        queries = [model.temporal_processor(tok[s:s + CLIP].float().reshape(1, -1, DIM))[0] for s in range(0, 110, 3)]
    return model, refs, queries


def test_scores_match(setup):
    model, refs, queries = setup
    kv = model.reference_kv(refs)
    for q in queries:
        a = model.scores(q, refs).float().cpu().numpy()
        b = model.scores(q, refs, kv=kv).float().cpu().numpy()
        assert np.abs(a - b).max() < 2e-3 * max(1.0, np.abs(a).max())
        assert a.argmax() == b.argmax()


def test_matcher_decisions_match(setup):
    from progress_reward.matching import make_matcher

    model, refs, queries = setup
    kv = model.reference_kv(refs)
    progress = (np.arange(100) + 2) / 104
    with torch.inference_mode():
        self_best = np.array([float(model.scores(refs[i], refs).max()) for i in range(100)], np.float32)
    for config in ({"matcher": "rule"}, {"matcher": "hmm", "hmm": {"emission": "absolute"}},
                   {"matcher": "hmm", "hmm": {"emission": "relative"}}):
        m = make_matcher(config, progress.astype(np.float32), self_best)
        sa = sb = m.initial(0.0)
        for q in queries:
            sa, ja, fa = m.step(sa, model.scores(q, refs).float().cpu().numpy())
            sb, jb, fb = m.step(sb, model.scores(q, refs, kv=kv).float().cpu().numpy())
            assert (ja, fa) == (jb, fb), config
