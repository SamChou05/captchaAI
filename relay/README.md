# Captcha AI

Captcha AI distributes short tasks to publisher websites. The operator studio shows the input, attempts, and output for each task. The first environment is a shared video edit. Visitors choose moments from footage, compare trims, assemble a timeline, and review the cut. The studio exports the approved film and the records behind it. A separate invitation gives one editor the same footage and brief as a control.

## Run the pilot

Run these commands from the `relay` directory on macOS or Linux, with Python 3.11 or newer.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt imageio-ffmpeg==0.6.0
.venv/bin/python service.py --port 8796
```

Open the [operator studio](http://127.0.0.1:8796/) or the [one-button test page](http://127.0.0.1:8796/demo). The first start creates one collection run. Studio data survive a restart in the `.state` directory. Rendered films and delivery bundles are cached in `.state/renders/`. A native FFmpeg on PATH can be used in place of the Python FFmpeg binary package.

To test the embed on a second origin, start `.venv/bin/python local_publisher.py` in another terminal and open the [local test page](http://localhost:8797/). Press **Test challenge**, choose a frame, and press the same button again. You can also skip or press Escape. Each opening creates a local test sample, even when the collection queue is empty. The same browser can submit repeatedly. Landing on the page allocates no work.

Open the [test records](http://127.0.0.1:8796/#tests) to inspect the options shown, choice, and event timing for a sample. Test records are stored separately from publisher activity and collection runs. On a real publisher, the card accepts available trim or comparison work. Every thumbnail represents a specific source interval. Longer sequencing and review tasks are available in the [full editor](http://127.0.0.1:8796/contribute).

The studio follows two product patterns. Prime Intellect groups evaluations into runs with inspectable rollouts. Braintrust lets you select a result row to inspect its input, output, and trace. Captcha AI applies those patterns to visitor attempts and captured events. [Prime Intellect development guide](https://docs.primeintellect.ai/verifiers/development) · [Braintrust trace viewer](https://www.braintrust.dev/foundations/how-to-read-a-trace)

## Follow one film

1. Each source shot opens two independent trim assignments. Moving the start and end handles changes the actual footage used in the film.
2. A new participant compares both trims. When every shot has a selected trim, someone orders the clips and can leave shots out to meet the brief.
3. A fresh reviewer watches the sequence. Approval completes the run. A requested revision creates a new assembly and review, retaining both the earlier proposal and the reviewer's note.
4. In the studio, open the completed run to play the film, inspect competing edits, or download the dataset. The ZIP includes the MP4, edit list, trace, manifest and exact source proxies and posters. The action graph preserves multiple independent attempts, selected branches and later revisions.
5. Under **Single-editor controls**, generate an invitation. One person can freely trim, order, and preview all shots before submitting. Copy the private invitation when it is created. The control has the same footage and time limit. Its recorded approval is the editor's own submission. Have independent judges score completed films with the same brief and their origins hidden when testing whether relay quality matches the solo control.

## Host the widget on another website

In **Publishers**, register the site's name and exact origin and copy its embed. Point `data-trigger` at the button that should open the challenge. Each registered site receives its own ID and attribution. The embed opens an isolated iframe when that button is activated.

```html
<button type="button" id="continue-button">Continue</button>
<script defer src="https://captcha-ai.example/embed.js" data-publisher="YOUR_PUBLISHER_ID"
        data-mode="gate" data-trigger="#continue-button"></script>
```

Connect the publisher's own action in its JavaScript. Provide a click handler if the page should continue when the embed fails to load.

```js
const trigger = document.querySelector('#continue-button');
trigger.addEventListener('cutroom:continue', continueOnSite);
trigger.addEventListener('click', event => {
  if (!event.defaultPrevented) continueOnSite();
});
```

Allow the Captcha AI origin in the publisher's `script-src`, `style-src`, and `frame-src` directives. The completion event includes a `detail.status` of `submitted`, `skipped`, `empty`, or `unavailable`. It controls the publisher interface. Use server records for accepted submissions. The optional film pick provides no identity or bot check. For a full inline editor, place the same script in the page body and omit `data-mode` and `data-trigger`.

The service reports widget loads, granted assignments, submissions, explicit skips and expired assignments for each publisher, with CSV export. Loads include iframe reloads. A visitor is an anonymous browser identity scoped to one publisher. Cleared or blocked storage and the same person using multiple websites can yield multiple identities. The software does not determine that everyone is a distinct human or transfer money.

## Deploy to a public host

The service uses persistent SQLite storage and native FFmpeg. Deploy one instance on a Linux host with Docker Compose and a persistent disk. For the included HTTPS proxy, point a domain at that host and make ports 80 and 443 reachable. Use a publicly authorized media campaign before collecting external traffic. Set a real domain and keep the operator credential in your secret manager.

```sh
export RELAY_DOMAIN=captcha-ai.example
export RELAY_PUBLIC_ORIGIN="https://${RELAY_DOMAIN}"
export RELAY_ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(36))')"
docker compose -f compose.yaml -f compose.public.yaml up -d --build
```

Enter the value of `RELAY_ADMIN_TOKEN` in the studio to administer runs, invites and publishers. The first-party demo is served at `/demo`. An existing HTTPS reverse proxy can instead forward to the application port using `docker compose up -d --build`. Keep public media on this origin or forward the same `/media/` paths through an edge cache that supports range requests. The files are content-addressed. Native access logging is disabled. Configure any external proxy to omit invitation URLs and request bodies from logs.

| Setting | Purpose |
| --- | --- |
| `RELAY_PUBLIC_ORIGIN` | Canonical HTTPS service origin or a local HTTP origin. The browser API and registered embed permissions use it. |
| `RELAY_ADMIN_TOKEN` | Bearer credential for the studio API. Use at least 24 characters on a network deployment. A direct loopback-only session can use the studio without a token. |
| `RELAY_DATA_DIR` | Database, initialization lock, render cache and downloadable bundles. The container uses its persistent `/data` volume. |
| `RELAY_MANIFEST`, `RELAY_MEDIA_DIR` | Versioned campaign JSON and corresponding media directory. Each new run freezes its entire manifest. Keep the old hashed files available when changing campaigns. |
| `RELAY_LEASE_SECONDS` | Assignment lifetime, 300 seconds by default. A retry from the same browser resumes its current lease. Expired work becomes eligible again. |
| `RELAY_SEED_RUN` | Set to `0` to leave a new database without a seeded run. |

Use SQLite's backup API for live database backups. Keep the versioned source media, manifests and operator secret alongside the database backup in appropriately protected storage. Serve one persistent database per deployment. At publisher scale, measure sustained write throughput, peak asset traffic, queue depth and render latency on the target host. Run media behind a CDN and isolate rendering from assignment traffic when those measurements warrant it. Multiple independent replicas with private SQLite disks would dispatch conflicting work.

## The first campaign

The included brief asks for a silent effects montage of at most 12 seconds, drawing from three excerpts of the Goodsin Studios footage. Source cuts, time offsets, the pinned dataset revision, and SHA-256 hashes for the source members and proxies are in [manifest.json](manifest.json). The original GDPval brief covers a longer showreel with music, more footage and different grading criteria. A passing review applies to this smaller brief. [Original GDPval task](https://huggingface.co/datasets/openai/gdpval/viewer/default/train?row=58)

The included media are ready to play. To reproduce them from the original benchmark ZIP, run `.venv/bin/python prepare_media.py /path/to/reel.zip`. For another campaign, provide a manifest with the same structure and checked, content-addressed MP4/JPEG files in the media directory. The editor records fixed-domain editing operations, play/seek activity, comparisons, sequencing moves, submitted revision text, and timings. It does not observe the surrounding publisher page. Event time is reported by the browser; claim and commit times come from the server. A trace labels overflow when a visitor exceeds the event capture limit.

## Verification

```sh
.venv/bin/python -m unittest discover -v -s . -p 'test_*.py'
node tests/browser.cjs
node tests/play_gate.cjs
node tests/studio.cjs
.venv/bin/python tests/traffic.py --runs 20 --clients 8
```

The browser regressions need Node and Playwright with Chromium. Set `PLAYWRIGHT_MODULE` to an installed Playwright module and `CHROMIUM_EXECUTABLE` to a Chromium executable if they are outside the normal locations. `RELAY_TEST_PYTHON` selects the Python with FFmpeg support. Each test uses disposable databases. The full-editor test completes two trims per shot, three comparisons, a sequence, a requested revision and a final approval. The gate test covers repeated choices, exit paths, and isolation from the collection queue. The studio test follows a recorded choice from the test page into its trace and checks direct links, history navigation, media preview, and the mobile layout.

Set `CUTROOM_TEST_EXPORT_DIR` when running the browser test to keep its explicitly labeled automated MP4 and dataset ZIP. The traffic exercise runs HTTP requests against a temporary local server across three publisher origins. It checks that every run finishes with the expected number of accepted assignments and no outstanding lease. Its output includes assignment latency and elapsed time on that machine.

The local tests verify dispatch and assembly. Human participation, editor quality, operational cost per accepted film, and buyer willingness to pay require a real pilot.
