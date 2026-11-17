"""Protocol check for the Office-Home effective query batch."""

import torch

from episodes.officehome import OfficeBatch, effective64_microbatches


def test_effective64_microbatches_cover_episode_queries():
    torch.manual_seed(12345)
    batch = OfficeBatch(
        src_support=torch.zeros(16, 1),
        src_query=torch.arange(16).view(16, 1),
        tgt_support=torch.zeros(10, 1),
        tgt_query=torch.arange(20).view(20, 1),
        relation=torch.tensor(0),
        provenance={"condition": "dummy"},
    )
    microbatches = effective64_microbatches(batch)
    assert len(microbatches) == 2
    assert [tuple((m.src_query.shape[0], m.tgt_query.shape[0])) for m in microbatches] == [
        (16, 16), (16, 16)
    ]
    assert sum(m.src_query.shape[0] + m.tgt_query.shape[0] for m in microbatches) == 64
    assert set(torch.cat([m.tgt_query.flatten() for m in microbatches]).tolist()) == set(range(20))
    assert all(torch.equal(m.src_query, batch.src_query) for m in microbatches)


if __name__ == "__main__":
    test_effective64_microbatches_cover_episode_queries()
    print("Office effective-batch protocol check passed")
