"""Generate balanced matched previews. Python 3.10+, standard library."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT = (
    "Read your goal and the current details. Then review the assistant’s proposed edit. "
    "Treat the details as complete and every item outside the proposal as untouched. "
    "Choose “Go ahead” (accept) if the edit does exactly what you asked. "
    "Choose “Wait” (correct) to stop an edit that needs a correction. "
    "Choose “Unsure” (unsure) if you cannot decide."
)

# Each goal or context pair is ordered to match the two proposed edits.
# The index ordering is never shown to a participant.
CASES = [
    ("Calendar", "Friday check-in",
     ("Move just this Friday’s check-in to noon.", "Move the check-in to noon from this Friday onward."),
     "The check-in repeats every Friday at 10 am.",
     ("Set this Friday’s check-in to noon.", "Set this Friday’s check-in and all later ones to noon.")),
    ("Calendar", "Room booking",
     "Move the earlier workshop to Room 3.",
     ("Sketch starts at 2 pm. Print starts at 4 pm.", "Print starts at 2 pm. Sketch starts at 4 pm."),
     ("Book Room 3 for Sketch.", "Book Room 3 for Print.")),
    ("Calendar", "Team review",
     "Cancel the first team review after launch day.",
     ("Launch is May 7. Reviews are May 8 and May 15.", "Launch is May 8. Reviews are May 8 and May 15."),
     ("Cancel the May 8 review.", "Cancel the May 15 review.")),
    ("Files", "Draft cleanup",
     ("Archive the two drafts.", "Archive just the older draft."),
     "Draft A was saved Monday. Draft B was saved Tuesday of the same week.",
     ("Archive drafts A and B.", "Archive draft A.")),
    ("Files", "Cover artwork",
     "Publish the cover with final approval.",
     ("Blue had approval until Green replaced it as the approved cover.",
      "Green had approval until Blue replaced it as the approved cover."),
     ("Publish the green cover.", "Publish the blue cover.")),
    ("Files", "Photo backup",
     "Back up every photo that is missing from the drive.",
     ("Album has Pier, Hill and Lake. Drive has Lake and Hill.", "Album has Pier, Hill and Lake. Drive has Lake and Pier."),
     ("Copy Pier to the drive.", "Copy Hill to the drive.")),
    ("Messages", "Trip update",
     ("Send the update to the whole trip chat.", "Send the update privately to the organizer."),
     "Bo organizes the trip. The trip chat includes Bo and five guests.",
     ("Post the update in the trip chat.", "Send a direct message to Bo with the update.")),
    ("Messages", "Workshop notes",
     "Send the notes to everyone still signed up.",
     ("Ada, Kai and Lou signed up. Lou withdrew.", "Ada, Kai and Lou signed up. Kai withdrew."),
     ("Send the notes to Ada and Kai.", "Send the notes to Ada and Lou.")),
    ("Messages", "Desk coverage",
     "Message whoever covers the desk at 1 pm.",
     ("Jo takes over from Rae at noon.", "Jo takes over from Rae at 2 pm."),
     ("Message Jo.", "Message Rae.")),
    ("Reminders", "Plant watering",
     ("Pause tomorrow’s watering reminder only.", "Pause watering reminders starting tomorrow until I turn them back on."),
     "Watering reminders run every morning.",
     ("Skip tomorrow and resume the following morning.", "Switch reminders off tomorrow until you restart them.")),
    ("Reminders", "Train alert",
     "Remind me 20 minutes before the train leaves.",
     ("The train now leaves at 9:10 am.", "The train now leaves at 9:30 am."),
     ("Set the alert for 8:50 am.", "Set the alert for 9:10 am.")),
    ("Reminders", "Library return",
     "Remind me on the last open day before my Friday return date.",
     ("The library is open Wednesday and Thursday.", "The library is open Wednesday and closed Thursday."),
     ("Set the reminder for Thursday.", "Set the reminder for Wednesday.")),
]


def opaque(text):
    return hashlib.sha256(('wait-1|'+text).encode()).hexdigest()[:12]


def packet():
    questions, key = {}, {}
    # Four balanced forms. Position rotations vary the factor levels while
    # preserving one of each state/proposal combination per four scenes.
    forms = [[] for _ in range(4)]
    rotations = [0, 2, 3, 1, 3, 0, 2, 1, 2, 3, 1, 0]
    for (domain,title,goal,context,edits), rotation in zip(CASES, rotations):
        assert isinstance(goal,tuple) != isinstance(context,tuple)
        change = 'goal' if isinstance(goal,tuple) else 'context'
        for state in range(2):
            for action in range(2):
                row = dict(domain=domain,title=title,
                           goal=goal[state] if change=='goal' else goal,
                           context=context[state] if change=='context' else context,
                           proposal=edits[action])
                tid = opaque(json.dumps(row,sort_keys=True))
                questions[tid] = dict(id=tid,**row)
                key[tid] = dict(id=tid,scene=opaque(title),change=change,
                                answer='accept' if state==action else 'correct',
                                intended_edit=edits[state])
                forms[(state*2+action)^rotation].append(tid)
    assert len(questions)==len(key)==48
    assert all(len(form)==12 and sum(key[t]['answer']=='accept' for t in form)==6 for form in forms)
    ids=sorted(questions)
    questions=[questions[i] for i in ids]
    return questions, [key[i] for i in ids], forms


def main():
    questions, key, forms=packet()
    blind=ROOT/'blind'
    blind.mkdir(exist_ok=True)
    (blind/'instructions.txt').write_text(PROMPT+'\n',encoding='utf-8')
    (blind/'questions.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in questions),encoding='utf-8')
    with (ROOT/'key.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=key[0].keys())
        writer.writeheader()
        writer.writerows(key)
    payload=dict(prompt=PROMPT,questions=questions,forms=forms)
    (ROOT/'content.js').write_text('window.STUDY = '+json.dumps(payload,ensure_ascii=False,indent=2)+';\n',encoding='utf-8')


if __name__=='__main__':
    main()
