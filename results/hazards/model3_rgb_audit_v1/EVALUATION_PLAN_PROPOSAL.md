# Proposed development / evaluation split for Model 3A / 3B corrections (proposal, 2026-12-01)

**Status:** decided before any detector output of new recordings is seen. It needs Daniel's approval.

## Existing sessions

| session | role for RGB 3A / 3B | why |
|---|---|---|
| `20261130-151440` (day) | **development** | already used to develop and inspect everything |
| `20261130-185958` (night) | **independent evaluation**: viewed in this audit, never tuned on | stays independent as long as nothing is chosen from it |
| `20261201-074027`, `20261201-075216` (morning) | **independent evaluation** for RGB | RGB caches exist, from the LiDAR comparison, but no RGB result was inspected or tuned. Only contact sheets were viewed, to build scene segments |

## New recordings (in transfer)

1. **Integrity first:**
   - session IDs, paths, durations and frame counts, from the Mac agent's handoff;
   - SHA-256 manifests, verified independently with `scripts/verify_manifest.py`;
   - the files kept read-only and outside git.
   - No inference until this passes.
2. **Assign roles by whole session, before any inference.** Never split one session.
   - **Default: every new session is independent evaluation.** It is reserved for evaluating any registered
     correction (for example the frame-filling-box filter) once, after the correction is frozen.
   - **Exception, only with approval:** if a target hazard type (stairs, construction barriers, genuine pavement
     damage, undamaged pavement, night obstacles) appears in two or more sessions, one of them may be development.
     The choice is made from the scene descriptions, not from detector output.
3. **Scene segments and target cases from the imagery and ARKit only**, committed before any detector runs. This is the
   same procedure as `docs/decisions/2026-12-01-heldout-comparative-amendment.md`.
4. **Fresh CUDA inference:** only on approved sessions, one at a time, through `tools/guarded_run.py --gpu`
   (cap 8 GB). Caches are written to new files.
5. **Review:**
   - bounded review sheets (one seek per tile) and the streaming export, never full-length duplicate videos;
   - priorities: staircases, construction barriers, genuine pavement damage, ordinary undamaged pavement, night
     obstacles.
6. **Metrics:**
   - descriptive audit counts as in `REPORT.md`;
   - precision and recall only once a subset is annotated to `docs/datasets/MODEL3_ANNOTATION_PROTOCOL.md`.

## Not proposed here

Any change to models, thresholds, PR #6 or the perception filters needs separate authorisation and registration.
