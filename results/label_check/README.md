# Label accuracy hand-check (#18)

- `part2_labels_reviewed.csv`: the review sheet exactly as the reviewer filled it in.
- `part2_labels_scored.csv`: the same rows after the timing rule below was applied. Every changed row has a `[scored ...]` or
  `[not judged]` tag at the start of `note`.
- `../label_accuracy.json`: `cs2wm label-check score results/label_check/part2_labels_scored.csv --out results/label_accuracy.json`.

## Clip

Episode `dm-dm_20261112-060957_002-s008-c00`, frames 320 to 639 (320 frames, 20 s of play at 16 fps), played at half
speed with the label overlay (`cs2wm label-check render`). It is a bot from the Nov 12 batch, rendered after the
one-frame shift fix of #88. Part 1 (frames 0 to 319) found that bug and is not scored, and the optional part 3 was not reviewed.
Thresholds are the defaults from `config/cs2wm.yaml` and have not changed since the repo skeleton (`wasd_deadzone_ups` 30.0,
`jump_vz_min_ups` 100.0, `duck_eps` 0.02).

## Timing rule

Action `k` covers the window from frame `k` to frame `k + 1` (`docs/DATASET.md` section 3), so a correct label shows
up as a change in frame `k + 1`. The reviewer was not told this rule. On 11 transition rows they left `ok` blank and
wrote down the frame where the change appeared. Those rows were scored from that note:

| Note | Rows | Scored |
|---|---|---|
| change at `k + 1` | fire 451, 452, 501, 628; reload 502 | 1 (on time) |
| change at `k + 1` or `k + 2` | fire 326, 341, 427, 541, 560 | 1 (within one frame) |
| motion a few frames before the label | wasd 354 (`s down`) | 0 (label late) |

Every one-frame-late case is an LMB transition. Releases fit the muzzle flash and recoil animation of the last shot
still showing in frame `k + 1`.

## Not judged (25 rows)

- **Mouse, 10 frames (20 rows: x and y).** The reviewer flagged eight as possible recoil ("recoil?"). Seven of those fall
  during a spray or within two frames of its end, where the screen's recoil kick hides the aim change. The other two (330, 410) are the middle of a turn that the reviewer saw start a few frames
  earlier. The labels at those earlier frames already show the same turn (328 to 329, and the flick from 408), so the start is
  labeled too. The rows themselves were left unjudged.
- **WASD, 5 rows.** Three key releases (443, 509, 546) happen while the player is against a wall in that direction, so
  nothing on screen changes. One (565) is a one-frame `w` dropout the reviewer could not confirm, and one (444) was
  left blank.

## Result

| Group | Judged | Correct | Accuracy | Target |
|---|---|---|---|---|
| WASD | 41 | 40 | 97.6% | 90% |
| jump | 1 | 1 | 100% | 90% |
| crouch | 0 | 0 | n/a | 90% |
| fire | 18 | 18 | 100% | 90% |
| reload | 2 | 2 | 100% | 90% |
| weapon switch | 0 | 0 | n/a | 90% |
| mouse-x sign | 20 | 19 | 95.0% | 98% |
| mouse-x bin within 1 | 20 | 19 | 95.0% | 90% |
| mouse-y | 20 | 19 | 95.0% | 90% |

- Every judged group with at least 10 rows meets 90%. No thresholds were tuned.
- Mouse-x sign misses its 98% target by one row. The miss (frame 372) is a 0.11° label, the smallest nonzero bin and well
  under a pixel at 280 px wide, during a reload where the reviewer saw no aim change. The mouse-y miss is the same frame
  (also 0.11°). With 20 rows, one miss is 5 points.
- Crouch and weapon switch have no rows because the bot never crouched or switched in the clip. That matches the
  near-zero train label rates in `play_ratings.json` and the weak ratings for those controls in play.
- Systematic errors: none in the fire, reload or mouse direction labels. WASD onsets can lag by more than one frame when the player reverses
  direction (354), as `docs/DATASET.md` section 9 predicts for velocity-derived labels. Key releases into a wall
  are invisible.
