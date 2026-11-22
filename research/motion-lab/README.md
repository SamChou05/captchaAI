# Motion Lab

[Play the three games offline](index.html). A round lasts 2.4 seconds. Drag once to start and steer. Choose **Three choices** to freeze time at each decision, or **Timed choices** to get the same observations and 800 ms per decision. Level 2 changes what the player must infer while keeping the same duration. The optional local study asks for consent and offers a JSON export.

**Catch the Handoff is the clearest first study of human anticipation.** A robot prepares a throw to one of five bays and adjusts its aim slightly toward your glove as you move. Compare an early glance toward the intended bay with a glance elsewhere, keeping the intended landing and delivery time fixed. A catch is checkable. The human contribution is when and where someone first reaches, how they respond to the conflicting cues and how often they recover. The recipient of these labels could use them to choose between animations or robot approach policies. [Mechanic and timing tests](handoff.md)

**Send a Signal is the strongest test of adapting to another agent.** Steer a parcel to guide a postie toward a star. Some posties exaggerate the first hint of motion. The player can soften the signal, let the postie settle and then move the parcel to its destination. The opening images are identical across partner types. In the five-dock version the same gesture cannot succeed against both partners. The player's repair gesture could teach a simulated partner how a novice responds to a misunderstanding. [Mechanic and controls](signal.md)

**Steady the Ferry tests the cost of a delayed correction.** Move a counterweight to compensate for a crane loading cargo. Cargo slips as the deck tilts. A paired variant places a marker over the cargo’s center of mass. The human contribution would be the effect of that aid on corrective actions and strain across people and cargo arrangements. [Mechanic and controls](ferry.md)

## First comparison

Each game has 12 evaluation seeds, two levels and two variants, for 48 episodes. The variants share their underlying scene, so there are 12 independent seed families per game. The blinded reader and the image-based controls make one decision at ticks 0, 24 and 48 from rendered observations. The simulator then advances using each chosen position. Action windows are fixed across games. Positions remain in force until the next command.

| Successful episodes | Catch the Handoff | Steady the Ferry | Send a Signal |
| --- | ---: | ---: | ---: |
| Stay at the center | 12/48 | 0/48 | 0/48 |
| Blinded Codex reader, paused | 48/48 | 48/48 | 36/48 |
| Game-specific predictive control using rendered pixels | 48/48 | 48/48 | 48/48 |

The Signal reader missed all 12 five-dock cases with the partner that overshoots. It moved back toward center but left too much displacement, then followed the basket to the wrong dock. It received a more specific hint between the first and second decisions. The other games achieved perfect scores with time to think. On Handoff, keeping the reader’s first action fixed gave only six catches. Updating its action twice yielded 48. This demonstrates the value of later observations. To isolate the value of motion within each observation, compare a single frame to three consecutive snapshots on fresh scenes. [Reader protocol and scores](readers/)

The specialized controllers were developed on seeds 1001–1020 and frozen before evaluation on 910001–910012. They had access to game-specific instructions and development examples. Their decision inputs were pixels. **The intersection of cases missed by the reader and the predictive controller is empty.** Retain these three as research games. Their current versions give little basis for a verification claim. The live versus paused gap measured on longer minigames motivates speed controls, and its transfer to short interactions is an empirical question. [Gym-Anything-RT](https://arxiv.org/html/2610.37567v1)

## Test the human contribution

The pilot is ready for consented participants. It shuffles 12 trials covering all games, levels and variants. Each player sees four distinct seeds per game. The local export records trajectories, time, skips and interrupted rounds. For an estimate of first-visit difficulty, use the first encounter with each game in a session before practice, and report the very first trial of the session separately. Keep skips and interruptions in the assigned denominator and report them individually. Measure instruction-to-first-action time, completion time, final success and any interruption. Record whether the participant has practiced beforehand. To compare modes causally, randomly assign mode outside the current mode selector.

For Handoff, use the first five pilot reaches per cue to select the animation that leads to lower hand-to-intended-bay error at tick 24 (800 ms). Score the chosen cue on new people and held-out seeds against an always-aligned cue and a selection made with the same number of synthetic traces. Report final catches as well as early error. Evaluate all assigned trials, including failed catches, to avoid conditioning the data on the very cue being evaluated. Two deliberately different gaze cues make a good first calibration. A more consequential follow-up pairs two plausible motions whose relative legibility is genuinely uncertain in advance.

For Signal, compare a partner model fitted to a few actual repair gestures with a rule-based postie. Predict the novice’s next steering direction and magnitude after an overshoot on held-out players and dock layouts. Then randomly assign the fitted or baseline partner to assess whether that prediction improves deliveries. For Ferry, use a few traces to decide whether to turn the aid on, and test the decision on unseen players against always-on and always-off. Replaying a recorded gesture under a different partner holds the commands fixed, so estimating a person’s response to a changed partner requires fresh interaction.

The code provides resettable environments, observations, actions, transitions and terminal success rewards. These are usable for RL. Consented human traces would supply demonstrations and estimates of human behavior under the different partners. The simulator supplies its own reward. Human first-attempt success, timing, skip rate and incremental downstream value on these original games are open. The follow-up *Find Your Partner* makes the player’s own movement necessary to discover which robot responds.
