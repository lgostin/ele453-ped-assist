"""Same-mask mosaic: a mosaic sample combines only images whose class-supervision masks are identical.

**The problem:** `masked_loss.py` applies one mask per training sample, taken from the source of `im_file`, which is
the first image of a mosaic. Ultralytics' mosaic pastes 3 more images drawn from anywhere, so their unknown classes
would wrongly be supervised as background. So far that forced mosaic off.

**The fix:**
- **Group by mask:** every training image gets a group, the set of classes its source supervises exhaustively
  (`mosaic_masks_by_source` in data.yaml). Sources with identical sets share a group.
- **Draw partners in-group:** mosaic partners are drawn only from the first image's group. Ultralytics' recent-image
  buffer is used as usual, restricted to the group; if the buffer holds no image of the group, any image of the group
  is used.
- **Result:** every pasted image shares the first image's mask, so the masked loss stays exact.
- **Equivalence:** with a single group this draws the same random numbers as Ultralytics' `Mosaic.get_indexes`, so
  mosaic is unchanged when every class is fully supervised.

**Installation:** `SameMaskTrainer` replaces the `Mosaic` objects when the training dataset is built, before the
DataLoader starts its worker processes. Windows workers therefore receive the subclass.

**Other mixing augmentations:** MixUp, CutMix and copy-paste mix images in other ways and are refused while masks
differ (`masked_loss.check_no_mixing`).
"""
import random

from ultralytics.data.augment import Mosaic
from ultralytics.models.yolo.detect import DetectionTrainer


def source_of(im_file):
    return str(im_file).replace("\\", "/").rsplit("/", 1)[-1].split("__", 1)[0]


def mask_groups(im_files, masks_by_source):
    """Group id per image: images whose sources supervise the same set of classes share a group."""
    signature = {s: tuple(sorted(classes)) for s, classes in masks_by_source.items()}
    unknown = {source_of(f) for f in im_files} - set(signature)
    if unknown:
        raise ValueError(f"sources without a mask in mosaic_masks_by_source: {sorted(unknown)}")
    ids = {sig: k for k, sig in enumerate(sorted(set(signature.values())))}
    return [ids[signature[source_of(f)]] for f in im_files]


class SameMaskMosaic(Mosaic):
    def __init__(self, base: Mosaic, groups):
        self.__dict__.update(base.__dict__)                       # keep every setting of the original mosaic
        self.groups = list(groups)
        self.members = {}
        for i, g in enumerate(self.groups):
            self.members.setdefault(g, []).append(i)
        self.index_of = {f: i for i, f in enumerate(self.dataset.im_files)}
        self._group = None

    def get_params(self, labels):
        self._group = self.groups[self.index_of[labels["im_file"]]]
        return super().get_params(labels)

    def get_indexes(self):
        if self.buffer_enabled:
            pool = [i for i in self.dataset.buffer if self.groups[i] == self._group]
            if pool:                                               # one group: identical to random.choices(buffer, ...)
                return random.choices(pool, k=self.n - 1)
        return random.choices(self.members[self._group], k=self.n - 1)


def install(dataset, masks_by_source):
    """Replace every Mosaic in the dataset's transform tree; returns how many were replaced."""
    groups = mask_groups(dataset.im_files, masks_by_source)
    replaced = 0

    def walk(obj, depth=0):
        nonlocal replaced
        if depth > 6 or obj is None:                             # bounded traversal
            return
        for attr in ("transforms", "pre_transform"):
            child = getattr(obj, attr, None)
            if isinstance(child, list):
                for k, t in enumerate(child):
                    if type(t) is Mosaic:
                        child[k] = SameMaskMosaic(t, groups)
                        replaced += 1
                    else:
                        walk(t, depth + 1)
            elif type(child) is Mosaic:
                setattr(obj, attr, SameMaskMosaic(child, groups))
                replaced += 1
            elif child is not None:
                walk(child, depth + 1)
    walk(dataset)
    return replaced, groups


class SameMaskTrainer(DetectionTrainer):
    """DetectionTrainer whose training dataset uses same-mask mosaic when data.yaml has `mosaic_masks_by_source`."""

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        masks = self.data.get("mosaic_masks_by_source")
        if mode == "train" and masks:
            n, groups = install(dataset, masks)
            sizes = {g: groups.count(g) for g in sorted(set(groups))}
            print(f"[same-mask mosaic] replaced {n} Mosaic transform(s); images per mask group: {sizes}", flush=True)
            if getattr(self.args, "mosaic", 0) and n == 0:
                raise RuntimeError("mosaic is on but no Mosaic transform was found to restrict")
        return dataset
