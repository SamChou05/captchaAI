# Steady the Ferry

A crane lowers three crates onto a ferry. Slide a gold weight along the hull to keep the deck level for three deliveries. The cargo slips downhill when the ferry leans, so each movement changes what the player sees next. The strain gauge fills as the boat tilts. Finish with room left in the gauge to pass.

## What a human run can tell us

When someone steers a simulated machine, does marking the center of an incoming load help them anticipate a change, or do they wait for the machine to tilt? A team developing operator displays could use this experiment to compare the cue against the unassisted view, especially when two stacks have different heights. An assistant that predicts a person's next movement could use the trajectories to evaluate its predictions at each handover. Both uses depend on collecting actual input from people. Transfer to professional operators and physical equipment requires a separate study.

Each trial has three deliveries of 24 ticks. At 30 Hz the full crossing takes 2.4 seconds of simulation time. At ticks 0, 24 and 48 a new load appears. Its torque replaces the previous load over 12 ticks. In paused play the visitor selects one position per delivery and the simulator holds it for 24 ticks. In continuous play, record the desired horizontal position at each tick. The gold weight has finite travel speed in both modes. The pass rule is RMS normalized tilt below 0.205 over all 72 ticks. The cutoff is a design choice pending a human pilot.

- Level 0 shows a single stack of three identical crates. Level 1 separates the crates into a stack of two and a single crate. Given the same seed, their mass-weighted center is identical in both levels. For any fixed action sequence all four level and cue combinations yield the same strain.
- Variant 1 puts a turquoise triangle above the incoming cargo's center of mass. Variant 0 shows the crates alone. Randomly assign the cue and level before each participant's first trial, balancing seeds across participants. To estimate the cue effect compare first-trial mean strain and pass rate within level and play mode, including failures. Record abandonment separately. A second arm with a brief explanation of the symbol could test whether the visual cue is self-explanatory.
- For a consented dataset, store the game revision, seed, level, cue, play mode, desired position sequence, actual presentation and input times, and completion status. These positions are the labels for learning human behavior. Replay reconstructs actuator position, load, tilt, strain and the score. For people who cross the neutral position, time to cross after a load reversal is one behavioral measure. Include the fraction who never cross. In paused mode use decision time and chosen position. Elapsed wall time includes time spent observing each delivery.
- For a prediction test, hold out both people and seeds. Predict each person's next position from their recent actions and the visual history. Compare against holding their last position, a delayed correction based on tilt, and a delayed correction based on crate centroid, fitting any delays on training people. Report error around load changes and throughout the crossing. An RL agent can already optimize simulator strain using generated experience. The extra target human trials supply is how people respond to an interface under a given time budget.

## Sanity checks and shortcuts

All figures below use integer seeds 0 through 9,999 at level 1, variant 0. These automated policies read simulator coordinates. The three-decision policies hold each choice for 24 ticks. Coordinates for load center, stacks and tilt are in game units. The desired rail position x is in [0,1].

| Policy | Pass rate |
| --- | ---: |
| Hold x at 0.5 | 2.08% |
| Repeat the fixed sequence 0.32, 0.68, 0.32 | 16.83% |
| Move 0.18 from neutral opposite the taller stack | 61.06% |
| Move 0.18 opposite the unweighted midpoint of the two stack locations | 68.61% |
| Move 0.18 opposite the true center of mass | 98.88% |
| Call control at each handover | 100% |
| Call control 6 ticks after each handover, holding the previous target until then | 91.25% |
| Same delay of 9 ticks | 48.80% |
| Every tick set x to 0.5 + (weight − 1.4 × heel) / 2, clamped to the rail | 100% |

The sign-only rule nearly solves the game. The feedback rule succeeds without inspecting any crates. An image observer could try measuring deck angle and weight position. With a 300 ms delay even the privileged three-choice rule struggles, so examine human completion before using the cutoff for access decisions. These tests establish mechanical solvability. A CAPTCHA claim would require a human and a model tested on identical frames and action opportunities.
