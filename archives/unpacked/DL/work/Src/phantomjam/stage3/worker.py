"""Spawned-worker entry (picklable by reference): install the stage-3 registry, then run stage2's own worker."""


def work(args):
    from phantomjam.stage3.registry import install
    install()
    from phantomjam.stage2 import sweep as S2
    return S2._work(args)
