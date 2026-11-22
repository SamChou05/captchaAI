"""The human holds an onion. Their partner must vacate the pot and serve soup."""

from collections import deque

from engine import MOVE, Kitchen

GRID = ["XXPXX", "O  2O", "X1  X", "XDXSX"]
TILE = (2, 1)
HORIZON = 16
ACTIONS = dict(zip("UDRL.I", MOVE))
TRIALS = (
    (3, "pbt"),
    (1, "ppo_bc"),
    (3, "ppo_sp"),
    (1, "pbt"),
    (1, "ppo_sp"),
    (3, "ppo_bc"),
)


def room(cache):
    return Kitchen(cache, "cramped_room", GRID)


def start(kitchen, side):
    s = kitchen.initial()
    person, agent = s.players
    person.update_pos_and_or((side, 1), (side - 2, 0))
    person.set_object(kitchen.object_type("onion", person.position))
    agent.update_pos_and_or(TILE, (0, -1))
    agent.set_object(kitchen.object_type("soup", TILE, ("onion", 3, 20)))
    return s


def run(kitchen, side, agent, human_moves):
    """Run up to 16 ticks. Supply actions as a sequence or a reactive function."""
    state = start(kitchen, side)
    deposited = delivered = False
    finished = None
    n = HORIZON if callable(human_moves) else len(human_moves)
    assert n <= HORIZON
    for t in range(n):
        ha = human_moves(state, t) if callable(human_moves) else human_moves[t]
        aa = kitchen.partner(state, agent, 1)
        human, partner = state.players
        holding = human.held_object
        next_state, reward, _ = kitchen.game.get_state_transition(state, (ha, aa))
        if (
            human.position == TILE
            and human.orientation == (0, -1)
            and holding
            and holding.name == "onion"
            and not next_state.players[0].held_object
        ):
            deposited = True
        if (
            reward
            and partner.held_object
            and partner.held_object.name == "soup"
            and aa == "interact"
        ):
            delivered = True
        if deposited and delivered and finished is None:
            finished = t + 1
        state = next_state
    return state, finished


def scripted(kitchen, i, moves):
    return run(kitchen, *TRIALS[i], [ACTIONS[m] for m in moves])


def shortest(kitchen, state, avoid):
    """Plan to the pot, optionally treating the partner's current cell as blocked."""
    player = state.players[0]
    if player.held_object is None:
        return MOVE[4]
    queue = deque([(player.position, player.orientation, None)])
    seen = set()
    while queue:
        pos, face, move = queue.popleft()
        if (pos, face) in seen:
            continue
        seen.add((pos, face))
        if pos == TILE and face == (0, -1):
            return move or MOVE[5]
        for d in MOVE[:4]:
            q = (pos[0] + d[0], pos[1] + d[1])
            if avoid and q == state.players[1].position:
                continue
            if kitchen.game.terrain_mtx[q[1]][q[0]] != " ":
                q = pos
            queue.append((q, d, move or d))
    return MOVE[4]
