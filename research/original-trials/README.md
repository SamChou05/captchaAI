# Three original one-move research tasks

Three research chats created 98 original cards spanning different kinds of reasoning. For each family, a fresh Codex context viewed the participant instructions and the images in opaque filename order, with the answer key hidden. It could inspect the images without a time limit. Each observer saw the entire bank, including variants of the same templates, and received no correctness feedback. These are exploratory model reads. Human performance, time, and usefulness to a learning system still need measurement.

| Bank | Action and reasoning | Blinded result | What people could contribute |
| --- | --- | --- | --- |
| [Pass the Corner](pass-the-corner.zip) | Tap the towel corner that prepares the recipient for a specified fold. Change the next motion while keeping the starting towel and final shape fixed. | 36/36 correct across nine layouts, including turned tips. No requests for a clearer view. | Which poses elicit a request to see more. Test whether those requests predict where a real recipient would regrip. |
| [Whale Bath](whale-bath.zip) | Cork one of two valves to keep a floating whale higher. The original waterlines can stay identical as valve order changes the best intervention. | 32/32 correct, including eight pairs with opposite answers and identical original waterlines. | Which apparently idle events people consider when imagining a different outcome. |
| [Paper Eclipse](paper-eclipse.zip) | Shade two stars so the egg hatches under exactly one of two possible charts. Another person could identify the governing chart from the resulting postcard. | 30/30 logically informative choices. Every choice made the left chart hatch and the right chart fail. | Which equally valid clues a recipient can read quickly. Shuffle chart positions independently for recipients and test both outcomes. |

**Decision.** Drop these versions as proposed ways to distinguish people from the tested model. All three are amenable to a short rule. The towel has a countable grid. The bath has an explicit averaging rule. Each eclipse has a distinctive row that can be preserved while suppressing the other chart. Increasing the number of steps within these templates produced no model errors. Each bank remains usable for a study of human perception or teaching. Paper Eclipse has the most direct test of the value of a human answer because a second person can judge its usefulness independently.

## Materials and scoring

Each archive contains the original generator, its README, a participant folder with phone-sized cards, a separate key, and `recorded-choices.csv` at the archive root. The archive READMEs describe the design before these model reads. Share only the participant folder for a blind study. No participant data were collected. The three contexts used the same default session model configuration, with no exact checkpoint identifier exposed. The model selected a response in text after viewing each card. The study tests reasoning from the displayed information.

Run `python3 score.py` in this directory to check all recorded choices against the archived keys. The script uses only the standard library. After extracting each archive, follow its README for a separate regeneration check. All three archives passed that check after extraction.
