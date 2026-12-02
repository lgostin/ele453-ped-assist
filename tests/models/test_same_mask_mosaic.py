"""Same-mask mosaic (models/hazards/same_mask_mosaic.py) on synthetic datasets, without training."""
import pickle
import random
from types import SimpleNamespace

import pytest
import torch
from ultralytics.data.augment import Compose, Mosaic

from models.hazards import masked_loss as ml
from models.hazards import same_mask_mosaic as smm

FILES = [f"/v/images/train/{s}__img{i}.jpg" for i, s in enumerate(["a"] * 6 + ["b"] * 6 + ["c"] * 4)]
MASKS = {"a": ["person", "dog"], "b": ["person"], "c": ["dog", "person"]}       # a and c share a mask


def dataset(buffer=None):
    return SimpleNamespace(im_files=FILES, cache=None, buffer=list(range(len(FILES))) if buffer is None else buffer)


def mosaic(ds):
    return smm.SameMaskMosaic(SimpleNamespace(dataset=ds, n=4, buffer_enabled=True), smm.mask_groups(ds.im_files, MASKS))


def test_groups_follow_the_mask_not_the_source():
    g = smm.mask_groups(FILES, MASKS)
    assert g[0] == g[12] != g[6]                 # sources a and c (same mask) pool; b is separate
    with pytest.raises(ValueError):
        smm.mask_groups(FILES + ["/v/images/train/z__x.jpg"], MASKS)


def test_partners_always_come_from_the_first_images_group():
    m, g = mosaic(dataset()), smm.mask_groups(FILES, MASKS)
    random.seed(0)
    for first in range(len(FILES)):
        m._group = g[first]
        for _ in range(50):
            assert all(g[i] == g[first] for i in m.get_indexes())


def test_fallback_when_the_buffer_holds_no_image_of_the_group():
    m, g = mosaic(dataset(buffer=[0, 1, 2])), smm.mask_groups(FILES, MASKS)   # buffer: group of a only
    m._group = g[6]
    assert all(g[i] == g[6] for _ in range(20) for i in m.get_indexes())


def test_one_group_draws_exactly_what_ultralytics_draws():
    ds = dataset()
    single = smm.SameMaskMosaic(SimpleNamespace(dataset=ds, n=4, buffer_enabled=True), [0] * len(FILES))
    single._group = 0
    ref = SimpleNamespace(dataset=ds, n=4, buffer_enabled=True)
    random.seed(7)
    ours = [single.get_indexes() for _ in range(100)]
    random.seed(7)
    theirs = [Mosaic.get_indexes(ref) for _ in range(100)]
    assert ours == theirs


def test_install_replaces_nested_mosaics_and_survives_pickling():
    ds = dataset()
    ds.transforms = Compose([Compose([Mosaic(ds, imgsz=64, p=1.0)])])
    n, _ = smm.install(ds, MASKS)
    inner = ds.transforms.transforms[0].transforms[0]
    assert n == 1 and isinstance(inner, smm.SameMaskMosaic)
    copy = pickle.loads(pickle.dumps(ds.transforms))           # how Windows DataLoader workers receive it
    assert isinstance(copy.transforms[0].transforms[0], smm.SameMaskMosaic)


def test_mosaic_is_allowed_with_masks_only_when_grouped():
    masks = {"a": torch.tensor([1.0, 1.0]), "b": torch.tensor([1.0, 0.0])}
    args = SimpleNamespace(mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0)
    with pytest.raises(ValueError):
        ml.check_no_mixing(args, masks)
    ml.check_no_mixing(args, masks, grouped_mosaic=True)
    with pytest.raises(ValueError):
        ml.check_no_mixing(SimpleNamespace(mosaic=1.0, mixup=0.1, cutmix=0.0, copy_paste=0.0), masks, grouped_mosaic=True)
