# Photo cleanup, one tap

The preview asks “Tap one thing you’d remove” on an unmarked photo. Keep as is, Unsure and Skip are distinct. One tap finishes the task. Trying another photo is optional. All eight unedited photos are [CC0 with source hashes](../../editor-repair/pilot/assets.json). They are **different** from the archived photos used for the [ranking experiment](../confirm/PLAN.md). No real edits, model training, website access decisions or uploads. Export requires a deliberate opt-in. Only the visitor gets the file.

### What to find out with consenting people

Start with one randomly assigned photo per first-time visitor. Count unaided first actions, skips, uncertainty and time from image availability, keeping interrupted attempts separate. Ask afterward what they thought they were doing. Only include the first round in first-time results. A recorded tap alone cannot prove comprehension. Closing the file before an action leaves no log, so an observer needs to count starts and abandonments. Tab focus and prior familiarity may affect times. The image task requires sight. Keyboard and skip options are available.

These eight images suffice for an instruction check. To test lab value, use a larger fresh, rights-cleared image batch selected independently of people's answers. Freeze model proposals and audience forecasts before collecting unprompted responses. Randomize separate people to freehand marks versus one point or Keep as is. Compare one and three **different** people per image against extra model forecasts. Keep all first responses, including keep, unsure and skips. Report support among the half selected for an offer plus the offer-or-keep decision without a quota, using independent viewers. Test actual before/after editor preferences separately with the unchanged photo as a choice. Compare cost in visitors, along with any gains. A reported preference has no verifiable right answer. Nobody should lose access based on it.

The question shortens Fried's remove-or-tone-down, multi-region brush prompt. Removing the tone-down option and limiting to one location may change what gets selected. A “Keep” tap is more explicit than a blank historical mask. Only a comparison of the interfaces will resolve the difference. No first-time participant results have been collected here. Any future collection or reuse needs its own informed consent. No permission to transfer or sell responses is implied by downloading the file.

### Local build and checks

Place the eight JPEGs at the download URLs in the manifest in a directory as `<name>.jpg`. Run the following from this folder. The packaging step rejects unexpected hashes and licenses. Open the output HTML as a local file, with no server.

```sh
python3 build.py /path/to/original-jpegs /tmp/photo-tap.html
node check.cjs /tmp/photo-tap.html /path/to/chromium
```

The check uses an installed playwright-core. It plays all rounds offline across four viewport sizes, checks normalized coordinates, keyboard selection, distinct skip/unsure/keep, duplicate taps, export gating, clearing and reload. Export records a relative duration, order, image ID, input method, interruption flag and response. There is no device identifier, persistent browser state or automatic transmission. The lab decision and CAPTCHA claims require separate tests.
