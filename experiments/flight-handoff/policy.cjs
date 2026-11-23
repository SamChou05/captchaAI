'use strict';

// Contributors share the public trip card and the UI action vocabulary. They
// keep no private state. A new contributor can therefore start mid-trip.
const fieldOrders = [
  ['from', 'to', 'departure', 'returning', 'passengers', 'cabin'],
  ['passengers', 'cabin', 'to', 'from', 'departure', 'returning'],
  ['cabin', 'departure', 'returning', 'from', 'passengers', 'to']
];

function readGoal(card) {
  return {
    oneWay: card['Ticket Type'] === 'One-way',
    from: card['Departure City'],
    to: card['Destination City'],
    departure: String(card['Departure Day']),
    returning: String(card['Returning Day'] ?? ''),
    passengers: Number(card.Passengers),
    first: card['Seat type'] === 'First'
  };
}

function makeTeacher(style) {
  const order = fieldOrders[style];
  if (!order) throw new RangeError('Unknown contributor style: ' + style);
  return (card, screen) => {
    const goal = readGoal(card);
    if (screen.oneWay !== goal.oneWay) return goal.oneWay ? 'oneWay' : 'roundTrip';
    for (const field of order) {
      if (field === 'passengers') {
        if (screen.passengers < goal.passengers) return 'morePassengers';
        if (screen.passengers > goal.passengers) return 'fewerPassengers';
      } else if (field === 'cabin') {
        if (screen.first !== goal.first) return goal.first ? 'first' : 'coach';
      } else if (field !== 'returning' || !goal.oneWay) {
        if (screen[field] !== goal[field]) return field;
      }
    }
    return 'submit';
  };
}

// A deliberately task-specific representation. The learner gets relationships
// between visible form fields and the visible trip card. It sees no teacher,
// visitor identity, step index, reward or internal grader state.
function features(card, screen) {
  const goal = readGoal(card);
  return [
    Number(goal.oneWay) - Number(screen.oneWay),
    goal.from === screen.from,
    goal.to === screen.to,
    goal.departure === screen.departure,
    goal.oneWay || goal.returning === screen.returning,
    Math.sign(goal.passengers - screen.passengers),
    Number(goal.first) - Number(screen.first)
  ];
}

function labelCounts(rows) {
  const counts = new Map();
  for (const {action} of rows) counts.set(action, (counts.get(action) || 0) + 1);
  return counts;
}

function entropy(counts, size) {
  let result = 0;
  for (const count of counts.values()) {
    const p = count / size;
    result -= p * Math.log2(p);
  }
  return result;
}

function fitTree(rows, columns) {
  const counts = labelCounts(rows);
  // Equal counts use alphabetical order, independently of row arrival order.
  const labels = [...counts.keys()].sort();
  const prediction = labels.reduce((best, next) => counts.get(next) > counts.get(best) ? next : best);
  const node = {prediction};
  if (labels.length === 1) return node;

  let bestEntropy = entropy(counts, rows.length);
  let bestGroups;
  for (const column of columns) {
    const groups = new Map();
    for (const row of rows) {
      const value = row.features[column];
      if (!groups.has(value)) groups.set(value, []);
      groups.get(value).push(row);
    }
    let conditionalEntropy = 0;
    for (const group of groups.values()) {
      conditionalEntropy += group.length / rows.length * entropy(labelCounts(group), group.length);
    }
    // Equal gains retain the earlier feature.
    if (conditionalEntropy < bestEntropy - 1e-12) {
      node.column = column;
      bestGroups = groups;
      bestEntropy = conditionalEntropy;
    }
  }
  if (bestGroups) {
    node.children = new Map();
    const remaining = columns.filter(column => column !== node.column);
    for (const [value, group] of bestGroups) node.children.set(value, fitTree(group, remaining));
  }
  return node;
}

// Behavioral cloning with an ID3 categorical decision tree. Each observed
// action is one training example. The optional final feature is the previous
// action, reset per supplied episode. Equal gains prefer screen features.
// Unseen branches use the node's training majority.
function trainPolicy(episodes, {history = true} = {}) {
  function inputs(card, screen, previousAction) {
    const values = features(card, screen);
    if (history) values.push(previousAction ?? '<start>');
    return values;
  }
  const rows = episodes.flatMap(({goal, steps}) => steps.map(({observation, action}, index) => ({
    features: inputs(goal, observation, steps[index - 1]?.action), action
  })));
  // Without examples the fixed cold-start policy immediately submits the form.
  if (!rows.length) return () => 'submit';
  const tree = fitTree(rows, rows[0].features.map((_, column) => column));
  return (card, screen, actions = []) => {
    const values = inputs(card, screen, actions.at(-1));
    let node = tree;
    while (node.children?.has(values[node.column])) node = node.children.get(values[node.column]);
    return node.prediction;
  };
}

module.exports = {makeTeacher, trainPolicy};
