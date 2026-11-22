# Thread the Bead

[Download the offline study and six-tray demo](thread-the-bead.zip) · [Raw blinded choices](observations.jsonl)

Extract the archive and open `demo.html` to see the tagged cord highlighted after each pick. Open `index.html` for a 24-tray blinded study or `endpoint.html` for the spool-only control. A drag from bead to spool records two correspondences. Two taps and keyboard selection also work. The study requests opt-in and saves responses locally at the observer’s discretion.

**Can a known endpoint help validate an extra annotation along the cord?** The 96 original drawings form 24 quartets. Within each quartet the tagged start and all four spool assignments are identical, while the correct bead visits each row exactly once. Knowing the endpoint mapping alone gives 25% bead accuracy across the bank. The full path is known in these drawings, so we can audit the proposed filter by checking how many correct and incorrect beads it retains.

## First blinded model pass

Four contexts each answered one disjoint 24-image packet, with one member per quartet per context. Each answer gives the bead and spool rows, numbered 1–4 from the top. The contexts supplied one judgment per scene. The raw file preserves their records in packet order, 01 through 04.

| Level | Crossings | Bead correct | Spool correct | Both correct | Correct beads among accepted |
|---|---:|---:|---:|---:|---:|
| Open | 6 | 32/32 | 32/32 | 32/32 | 32/32 |
| Woven | 8 | 32/32 | 32/32 | 32/32 | 32/32 |
| Dense | 12 | 31/32 | 31/32 | 31/32 | 31/31 |
| **All** | | **95/96** | **95/96** | **95/96** | **95/95** |

The sole error was `ba85fa05e906063a` in packet 02. The answer (bead 3, spool 2) follows a different continuous cord. The tagged cord takes bead 4 to spool 1. Every response was internally consistent with one cord, and 23/24 quartets had all four pairs correct. The spool filter removed the single wrong bead and kept all 95 correct beads. Accepted precision was 100% and useful yield was 95/96 (98.96%). Even following a random cord consistently gives perfect accepted precision at 25% yield, so both denominators matter.

This model pass was near ceiling across the tested braid lengths. A single error gives little evidence about how reliably the filter catches other kinds of mistakes. Human accuracy, gesture time, the endpoint-only comparison and transfer to real cables remain open. The four contexts supply one pass over the bank. The raw logs contain row selections and item IDs. They omit timing and model configuration.

## Reproduce

From the extracted `thread-the-bead/` folder, run the following. Scoring uses the Python standard library. Rendering and the geometry audit require Pillow, tested with Python 3.12.13 and Pillow 12.3.0.

```sh
python3 score.py model observations.jsonl > scored.json
python3 generate.py --check
python3 audit.py --check
```

The archive contains the original protocol, generator, 96 blinded PNGs, separate key, browser test, raw observations and `model_summary.json`. The summary is the `summary` field of the scorer output. Verification checked archive integrity, exact packet order, unique item coverage, regenerated images and 832 crossings, and reproduced every score from the extracted files. The browser test covers 192 synthetic study responses and six demo reveals.
