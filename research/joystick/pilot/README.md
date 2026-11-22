# What did the joystick do?

[Open the single-clip pilot](index.html) or [play Duet](duet/index.html) directly in a browser. Both have free play and an optional consented study. The [persistent same-model study](/Users/samchou/.cache/captcha-research/joystick-wan64/index.html) uses the Duet interface with a separate external video bank. [Same-model protocol and rebuild](duet/BANK.md)

## Single clip

Watch once and name the camera motion. **Opposites** asks for a direction within one type of move. **Step or turn** asks whether the camera moved sideways or rotated in place in the same direction. **All eight** offers lateral steps, forward and backward movement, turns and tilts. The choice set appears after playback. Uncertainty and skip are separate responses. In free play the requested move appears after answering. The study hides the request and source during the trials. Agreement measures how clearly a camera command was conveyed.

The bank contains 16 WorldReward generations from 16 scenes and 16 original rendered controls from ten scenes. Each source has two clips per action. Every clip is silent H.264, 32 frames at 15 fps (2.133 s). The known control comes from the rendered camera pose. The generated label is the requested command. The benchmark’s existing human preference judgments cover entire 184-frame pairs. They answer a different question from this short, blind action report. [Generated source](../source/README.md) · [Reference renderer](../controls/README.md) · [Credits](NOTICE.md)

The study draws six distinct commands, two per choice format. Each command appears once per source, then all 12 trials are shuffled. The planner favors unseen clips and scenes. Choices unlock after one explicit play. Each JSON record includes the item, scene, source, requested and perceived actions, options, agreement, uncertainty, skipped or interrupted status, timing, frame diagnostics and prior exposure in this tab. Export requires consent. Clearing the session discards responses. Browser timings and frame counts are software observations. File names and requested moves are accessible to someone inspecting the catalog. The interface hides them during blinded trials.

## Paired clips

In [Duet](duet/index.html), drag the clearer of two synchronized views onto the move you perceived. Alternatively select the clip and then the move by tap or keyboard. Equally clear, unsure, skip and replay are available. The study samples eight pairs from 12, one matched and one new scene per action. A/B positions are randomized. Records retain the original clip side, action and replay history. Both panes share a single video clock. [Selection and validation](duet/ASSETS.md)

The [same-model bank](duet/BANK.md) holds the model setting, scene and requested move fixed within each of 64 pairs. The blind arm sees 34 frames (2.125 s) and reports a source and perceived pan or tilt. The independent informed arm sees the requested move and 81 frames (5.0625 s), then chooses A, B, equally faithful, neither, or unsure. Assign one coordinator link per person. A block of 16 links covers each pair once per arm, eight pairs per participant. The decisive test is whether blind choices predict independent informed judgments on new scenes. First-use human ease, model difficulty on the same inputs, and reranking benefit await measurement. The external bank stays in the local cache under its source terms.

## Build

Open `index.html` with its neighboring files for the linked experiences. For one portable single-clip file run `python3 build.py -o /private/tmp/joystick.html`. The output embeds the font, scripts, clips and notices. Give the builder one or more JSON arrays or JSONL manifests before `-o` to use custom media. Each record requires `id`, `path`, `action`, `scene`, and `kind` (reference or generated). Paths may be absolute or relative to the manifest. Actions are `left`, `right`, `turn_left`, `turn_right`, `forward`, `backward`, `tilt_up`, and `tilt_down`. Supply short MP4 files and `--credit` for custom material. Partial banks support the available formats. The study uses commands present in both sources.

To regenerate the bundled clips, first prepare the linked source and reference caches. From this directory run the following with Python and FFmpeg. The selection hashes pair IDs and sides, requires at least four identical initial action tokens of eight frames, and bypasses preference labels. Controls are selected for scene diversity and retimed from 20 to 15 fps. The catalog records source and derivative hashes.

```sh
python3 worldreward.py /private/tmp/joystick/worldreward /private/tmp/joystick/pilot-set --controls /private/tmp/joystick/controls/manifest.json
python3 build.py /private/tmp/joystick/pilot-set/manifest.json --install
```

## Offline verification

In headless Chromium, a full single-clip session presented 32 frames on each of 12 distinct scenes, with zero reported drops. Verified all formats, pointer and keyboard answers, consent, hidden-tab interruption, skip, discard and JSON download. Media hashes and frame counts were checked for all 32 files. Duet checks cover original-side mapping, shared-frame rendering, replay from frame zero, pointer drag, touch, keyboard, tie, unsure and export. On the persistent bank all 128 encoded files matched a repeat build, and every short prefix matched the first 34 decoded frames of its full clip. All 16 links passed assignment and export checks. In two additional independent offline contexts, a complete eight-pair session in each arm played every clip at normal speed, answered every item, and exported the same eight pair IDs. Media durations were 2,125 ms and 5,063 ms, with zero stalls. Rebuilding the single-file pilot from the two source caches also reproduced its bytes exactly. These were automated browser trials. Sessions made zero network requests.
