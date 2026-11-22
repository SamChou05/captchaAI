# Send a Signal

Steer a falling parcel left or right. During **Signal**, the raccoon postie watches the parcel and moves their basket toward the dock they think you intend. If they run past the starred dock, ease the parcel back toward the center. During **Land**, the postie has committed. Guide the parcel into their basket over the star. The player controls only the parcel. The receiver never reads the target.

## What makes it interactive

The receiver smooths the parcel’s actual horizontal position over time. A follower aims for the nearest dock to that position. A scout interprets the displacement from the center as a hint and projects it three times as far. Both start at the center and look identical. Their reactions reveal which interpretation is in use. On a five-dock board, steering directly at the star sends the scout to the outer dock. The player can correct the signal before the receiver commits, then finish the delivery with a larger movement.

The simulation runs for 72 ticks at 30 Hz. The receiver chooses a dock during ticks 0–47 and commits at tick 48. The final 24 ticks are for landing. The parcel and postie both have a movement limit per tick. Success requires a commitment to the starred dock and a parcel within 20 logical pixels of both its center and the basket at tick 72. The same input works in real time and in the paused condition with decisions at ticks 0, 24 and 48.

For a given seed, both receiver variants share every dock, the target, movement limits and timing. Level 0 has two docks, and level 1 adds three competing docks. The target is always one of the two original docks. On level 1 the two receivers’ successful signal intervals are disjoint. Replaying the same input trace for both receivers cannot win both rounds. A person can use the postie's early reaction to choose the appropriate correction.

## What a human trace could teach

The engine already knows a successful policy. The useful observation is **how a person changes their motion after seeing the other character misinterpret it**. For example, a player heads toward the star, sees the scout run past it, pulls back a little and then lands the parcel. A second player might make a much larger correction, send the postie back to the middle, and miss. The trajectory, visible receiver response and final catch distinguish these cases.

With consenting players, retain the seed, level, variant, mode, per-tick steering and result in the host’s replay format. The seed and actions reconstruct the scene. Diagnostics include the receiver's chosen dock, filtered position at commitment, first tick it anticipated the correct dock, changes of mind, and final catch and landing errors. The game module itself only returns state and scores. It has no storage or network calls.

A useful first test is whether a model of real players predicts **when and how far they correct after an overshoot**, on held-out people and layouts, better than a simple feedback rule. Compare matched seeds and randomize receiver assignment and order. Score delivery and correction separately in live and paused conditions. Direction alone often reveals which of the two inner docks is intended, so studying correction is more informative than predicting left versus right. A model that imitates players could serve as a partner for testing a cooperative policy. Whether better prediction improves cooperation with fresh people is the downstream experiment. No participant data or verification result exists yet.

## Sanity checks

Across 1,000 integer seeds per level and receiver, three decisions suffice. The privileged controller won every round. A feedback rule also won every round using only the star and postie positions. It aims at the star initially, checks for an overshoot at tick 24, reduces the displacement to 28% of the star’s offset if the postie is more than 7% of screen width beyond it, and heads for the star at tick 48. These are scripted checks of feasibility and a strong comparator for any proposed learned policy.

| Three-decision policy | Two docks, follower | Two docks, scout | Five docks, follower | Five docks, scout |
| --- | ---: | ---: | ---: | ---: |
| Privileged control | 100% | 100% | 100% | 100% |
| Feedback from visible positions | 100% | 100% | 100% | 100% |
| Aim at star throughout | 100% | 100% | 100% | 0% |
| Replay the other receiver’s privileged inputs | 100% | 100% | 0% | 0% |
| Hold center | 0% | 0% | 0% | 0% |

The bridge reproduced identical frames and results on replay, including identical initial frames across paired variants. The scripted policy reads numeric positions that are also visible on screen. Human timing, perception and enjoyment require actual play.
