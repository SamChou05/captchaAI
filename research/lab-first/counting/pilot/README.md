# Count Club

[Play eight pictures](/Users/samchou/.cache/captcha-research/counting/index.html) · [Opt into a single study round](/Users/samchou/.cache/captcha-research/counting/study.html)

Tap the number of objects that fit the question, including the specified color. The reveal shows the exact prompt given to the image generator, your answer and all five original reviewer answers. Use **0** for none, **9+** for nine or more, or **Not sure**. Keyboard digits work too. The eight demo pictures are handpicked for variety and can be replayed. The game presents different interpretations without grading them.

## Quick quantities

[Play seven three-choice pictures](/Users/samchou/.cache/captcha-research/counting/quick.html) · [Opt into the wording study](/Users/samchou/.cache/captcha-research/counting/quick-study.html)

The quick version asks how many of one thing appear in a particular setting. Choose **None**, **A few**, **Many**, or **Not sure**. The reveal shows the generator’s exact prompt, your choice and the five trained reviewers’ choices. The seven demo pictures cover distinct concepts, handpicked for variety. “A few” and “many” follow each person’s interpretation. The quick and exact versions have separate entry points and consent flows.

The study draws one of **239** images uniformly and independently assigns either the short menu or the original description menu with equal probability. The original arm uses the question in Figure A7 and the three full source sentences in their original order. The short arm asks a family-specific question and presents the three quantity labels. Each arm supports an unsure response and a skip, then collects clarity and enjoyment before revealing the picture’s history. The comparison measures the complete wording and presentation, including the layout needed to fit the longer choices. Figure A7 shows a radio-button and submit interface in the original annotation tool. This pilot uses a single tap for either menu. The source contains 120 Imagen-C and 119 Muse-A images across eight one-entity families, with 1,195 individual responses. We used the complete available replication pool. Timing and clarity for first-time visitors require new observations. [Task 2 and appendix](https://arxiv.org/html/2406.14774v2) · [Original question](https://arxiv.org/html/2406.14774v2/figs/appendix/annotation/estimation_screenshot.png) · [Source annotations](https://github.com/google-deepmind/geckonum_benchmark_t2i/tree/main/annotations) · [Snapshot](quick-pool.jsonl)

The study uses the same timer, interruption flag, consent, discard, lack of persistent browser storage and explicit download as exact counting. Its protocol is `count-club-amount-1`. The JSON includes the item ID, generator, source image ID, family, wording arm, displayed question and options, answer, target and five reviewer codes. Codes `0`, `2` and `3` refer respectively to “None,” “A few” and “Many.” They are category identifiers. Skip and unsure have separate response kinds and a null answer code. The local reveal uses the short labels in both arms. The initial checkbox refers to prior exposure to this three-choice game. Use the study link directly for first-time participants. The participant controls export and sharing.

Run the first command below to build from the local replica, or use the second to retrieve the pictures at build time. The published names end in `.png` for both generators and the bytes are JPEG-encoded. The builder preserves those bytes, checking each against the replication hash. It writes `quick.html`, `quick-study.html` and `quick-images/`. The quick game embeds its seven images and the study loads only the assigned local image.

```sh
python3 -B build.py --quick --images /private/tmp/lab-first/amount/replica/images
python3 -B build.py --quick --download --output ./local-quick
```

Offline Chromium tested all 239 items in both wording arms at four display sizes, covering 1,912 assignments with the question, controls and reveal fully in view. We verified all 1,195 responses and their original sentences, 20 explicit JSON downloads, both abstentions, consent, retry, discard and all seven demo pictures. A fresh build reproduced all 241 quick files byte-for-byte. The existing exact game’s entry-point checksums also matched their original values. The exact game rebuilt with the shared source passed its desktop/mobile flow regression. [Verification record](/private/tmp/lab-first/count-pilot/STATUS.md)

## Exact-count study protocol

Use the study link directly for a first-time visitor. After consent, the browser chooses one image uniformly from the full 640-image Muse-B test pool using cryptographic random numbers with rejection sampling. Each item has one picture and its exact original GeckoNum question. The visitor can select a count, choose **Not sure**, or **Skip picture**. Next they rate clarity and enjoyment on five-point scales or skip the ratings. The generation prompt and archived reviewer answers appear after that step. **End & discard** returns to consent. The initial checkbox records prior exposure. Entering from free play or starting a second round in the same study tab marks prior exposure.

The study keeps the response in memory until the visitor exits, reloads or closes the page. **Download response** saves one local JSON file on request. There is no server, telemetry, persistent browser storage or automatic submission. An analyst only receives a record if the participant chooses to share the downloaded file. Abandoned rounds are unobserved, so the fraction of explicit skips among exported records is conditional on export. The study uses a short self-report to identify first-time visitors and supports no cross-session identification. [Companion study](../keys/README.md)

The record contains the protocol, consent, prior exposure, item and source image IDs, load attempts, first response kind (`count`, `unsure` or `skip`), count label as a string or null, milliseconds to response, input method, image element width, viewport, control fit, interruption flag, ratings or null, prompt, requested count, exact question and original reviewer strings. The timer starts on the animation frame after the decoded picture and controls are displayed. For a completed pointer selection it measures time to pointer-down. Keyboard and accessibility activation use the activation time. Blur or backgrounding during the round flags an interruption. Only the first accepted response is used. Time excludes image decoding and the ratings step. The input method and display fields help assess precision across devices.

First-attempt agreement, skips, uncertainty, timing, clarity and enjoyment with consenting first-time people remain to be measured. Compare their counts to independently collected reviews, preserving valid disagreements about the pictured object. The original participants used a free-form interface and could give ranges. This pilot merges choices of nine or more into one button and offers uncertainty. Original review strings, including ranges and “10+,” are shown verbatim. [Original study](https://arxiv.org/html/2406.14774v2#A3.SS1)

## Local build

The builder uses Python 3's standard library. To rebuild from the published JPEGs already on this machine, run the first command. For a fresh copy, the second command retrieves the 640 pinned pictures, about 45 MB total, during the build. The source uses the DM Sans font and its license from the sibling pilot. Each picture is checked against its SHA-256. Both entry points open directly from the filesystem. The demo embeds its eight JPEGs and the study loads its assigned file from the adjacent `images/` folder. Keep the folder and both HTML files together to use the navigation links. [Font and license](../../cogen/pilot/fonts)

```sh
python3 -B build.py --images /private/tmp/lab-first/count-pilot/originals
python3 -B build.py --download --output ./local-game
```

The manifest contains the same 640 IDs as the key study. We matched all 640 original prompts, questions, target counts and 3,200 raw answers against the source CSVs. Five distinct annotator IDs contributed per picture. The manifest omits those personal IDs. We retrieved the original Muse-B JPEG bytes from the publisher, checked each against its storage MD5 and verified exact decoded RGB parity with the study's lossless PNG cache. The demo preserves the original JPEG bytes inside data URLs. A fresh offline build reproduced all 642 files byte-for-byte. [Pool manifest](pool.jsonl) · [Paired research results](../keys/README.md)

Offline Chromium 151 tested every study assignment at 1366×800, 390×844, 320×568 and 844×390. All 2,560 image, question, answer and reveal screens fit the corresponding viewport, with number buttons at least 44 px in both dimensions. We checked all eight demo rounds, replay, consent, before-reveal ratings, skip and uncertainty, mouse, touchscreen and keyboard, repeated and premature input, JSON downloads, decoder and export failures, retry, discard and reload. The tests observed zero HTTP requests and browser errors. They used synthetic input. [Local verification record](/private/tmp/lab-first/count-pilot/STATUS.md)

## Attribution

Pictures, prompts, questions and annotations are from *GeckoNum*, © 2024 DeepMind Technologies Limited, under CC BY 4.0. The publisher supplied the images and reviews. This pilot selects examples and supplies its own interface. The dataset authors are Ivana Kajić, Olivia Wiles, Isabela Albuquerque, Matthias Bauer, Su Wang, Jordi Pont-Tuset and Aida Nematzadeh. [Dataset & license](https://github.com/google-deepmind/geckonum_benchmark_t2i) · [Original images](https://storage.googleapis.com/geckonum_t2i_benchmark/index.html) · [Paper](https://arxiv.org/abs/2406.14774) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
