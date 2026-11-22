# Duet clips

The packet contains 12 scene families. Each trial compares two generators given the same source image and camera commands. Both clips show frames 0–31, covering the first four identical command tokens at 15 fps (2.13 seconds). The requested movement describes the input to the generators. A viewer's answer measures what came across. The benchmark's human preference covers the full 12.27 seconds, including later commands. [Benchmark design](../../source/README.md)

## Selection

| Requested movement | Matched block | Matched pair IDs | Model confidence gaps, points | Fresh pair ID |
| --- | --- | --- | --- | --- |
| Step left | 19 | wrb_0359, wrb_0654 | 9, 0 | wrb_0536 |
| Step right | 7 | wrb_0094, wrb_0191 | 2, 3 | wrb_0541 |
| Turn left | 22 | wrb_0390, wrb_0652 | 1, 30 | wrb_0079 |
| Turn right | 16 | wrb_0246, wrb_0613 | 3, 7 | wrb_0336 |

In each matched block, two scenes share a generator duo and starting command. Prior researchers formed blocks where the preferred generator switches between scenes. A fixed preference for one generator therefore wins once per block. We kept complete blocks disjoint from the single-clip pilot. For each scene we took the absolute difference in confidence points two independent model readings assigned to the requested movement, one per clip. Per command we chose the block containing the smallest gap, breaking ties by the larger companion gap and then lower block ID. Five pairs have gaps of at most three points. Human judgments of these excerpts would establish how often viewers find the two clips equally clear. [Block design](../../readers/README.md) · [Single-clip model readings](../../readers/responses.jsonl)

For each command in table order, we added one eligible family outside the single-clip pilot, both reader cohorts, the teacher sample and preceding picks. We selected the lowest SHA-256 of `duet-v1:` followed by the pair ID. These four cases are fresh relative to those samples. The matched cases reuse a sample conditioned on full-video preferences. The catalog omits benchmark verdicts. [Family definitions](../../source/README.md) · [Teacher sample](../../teacher/teachers.jsonl)

## Media and attribution

Derived from *WorldReward-Bench* by Yibin Wang, Zehan Wang, Junshu Tang and colleagues (2026), revision `4a4dae3c940f234944bd2151f17cfbb1bfab8049`, distributed under Apache 2.0 per the dataset card. We trimmed both videos, proportionally scaled and center-cropped each to 360 × 216, placed original left and right side by side and encoded a silent 720 × 216 H.264 MP4 at CRF 25. One video clock drives both views. Cropping can remove peripheral motion cues. The catalog maps each file to its source pair, image hash, family and both input video hashes. [Paper](https://arxiv.org/html/2609.03952v1) · [Pinned dataset](https://huggingface.co/datasets/CodeGoat24/WorldReward-Bench/tree/4a4dae3c940f234944bd2151f17cfbb1bfab8049) · [License](../Apache-2.0)

## Rebuild

With Python 3, FFmpeg with libx264, ffprobe and the prepared source cache, run from the repository root. [Cache preparation](../../source/README.md)

```sh
python3 -B research/joystick/pilot/duet/prepare.py /tmp/joystick/worldreward
```

An optional second path writes the catalog and media to a separate directory. The script checks scene digests, family uniqueness, command purity, stream format and decoded frame count. With FFmpeg 4.4.8, two builds produced byte-identical catalogs and media totaling 1,729,541 video bytes. A separate audit verified the 36 original image and video hashes against the pinned release and checked presentation times of all excerpts against frame index divided by 15. Independently assembling the decoded image planes from both originals by frame index and re-encoding them reproduced all 384 decoded frames exactly.
