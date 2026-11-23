'use strict';

// The first 24 profiles are held out. The last two are development fixtures.
// All people, employers, and addresses were invented for this follow-up.
const profiles = [
  ['Neris Pellin', 'Kettlefern Way', 'Mallow Reach', 'Maine', '04352', 'Copper Loom Studio', 'weaver', 'Old Mill Row', 'I need space for a floor loom.'],
  ['Oren Vessil', 'Acorn Dial Lane', 'Cloudwick', 'Oregon', '97334', 'Birchwheel Works', 'wheel builder', 'West Quay', 'A ground-floor entrance would help.'],
  ['Luma Torren', 'Silver Cress Road', 'Larkmead', 'Ohio', '44231', 'Mossbell Editions', 'proofreader', 'Maple Square', 'Please send the floor plan.'],
  ['Davon Kelwick', 'Lantern Stitch Lane', 'Clove Vale', 'Iowa', '50263', 'Red Spool Press', 'print technician', 'East Locks', 'I prefer a kitchen with a window.'],
  ['Mira Wensel', 'Plover Ring Drive', 'Teal Hollow', 'Vermont', '05443', 'Cobalt Chime Shop', 'repair coordinator', 'North Orchard', 'I can attend a Saturday viewing.'],
  ['Tavi Morren', 'Walnut Reed Street', 'Ternwell', 'Utah', '84321', 'Slate Apron Kitchen', 'baker', 'Depot Quarter', 'Covered bicycle parking would help.'],
  ['Sela Norrick', 'Marble Finch Road', 'Wrenhaven', 'Wisconsin', '53545', 'Amber Dial Instruments', 'calibration technician', 'Willow Steps', 'I would like a morning viewing.'],
  ['Keon Talven', 'Button Moss Lane', 'Blue Sedge', 'Virginia', '24416', 'Lilac Spindle Company', 'bookkeeper', 'Foundry Hill', 'I need room for a standing desk.'],
  ['Ivia Dreskin', 'Flaxwheel Court', 'Cairnwick', 'Kansas', '67401', 'Ochre Leaf Bindery', 'bookbinder', 'Harbor Terrace', 'I prefer wood flooring.'],
  ['Arvo Sellick', 'Fennel Glass Way', 'Rillbridge', 'Minnesota', '56303', 'Quiet Bobbin Textiles', 'dyer', 'Larch Green', 'Please include storage dimensions.'],
  ['Elva Tirren', 'Russet Kite Drive', 'Dovemarch', 'Idaho', '83301', 'Green Hasp Hardware', 'buyer', 'Brick Wharf', 'I would like an east-facing room.'],
  ['Jori Vandrel', 'Elm Button Street', 'Sparrow Bend', 'Indiana', '47404', 'Ivory Shuttle Works', 'machinist', 'Canal Gardens', 'An elevator would be helpful.'],
  ['Mavi Lorrel', 'Juniper Clasp Way', 'Briar Wick', 'Colorado', '80524', 'Violet Ledger Office', 'payroll clerk', 'South Esplanade', 'I can provide a move-in deposit.'],
  ['Rilo Denwick', 'Alder Bell Court', 'Finchmere', 'Michigan', '48602', 'Brass Foil Studio', 'engraver', 'Clocktower Row', 'I would appreciate a quiet bedroom.'],
  ['Tessia Orvel', 'Wicker Sail Lane', 'Sorrel Gap', 'Montana', '59601', 'Mauve Root Nursery', 'horticulturist', 'East Garden', 'I prefer a small outdoor space.'],
  ['Emon Carvell', 'Cedar Spoke Road', 'Mothridge', 'Kentucky', '40324', 'Plum Tread Workshop', 'pattern maker', 'Railway Crescent', 'I can tour on weekday afternoons.'],
  ['Nyla Vardell', 'Opal Thimble Way', 'Silverwake', 'Nebraska', '68508', 'White Sprig Ceramics', 'kiln operator', 'Parkside Circle', 'I need an outlet near the entry.'],
  ['Kiran Melver', 'Briar Kite Street', 'Hearthmere', 'Nevada', '89701', 'Umber Cask Goods', 'shipping clerk', 'Waterwheel District', 'Please tell me the laundry hours.'],
  ['Elan Vestryl', 'Satin Ash Lane', 'Dapple Cross', 'Arizona', '86301', 'Golden Wick Supply', 'order planner', 'West Market', 'A pantry would be welcome.'],
  ['Aro Pennick', 'Tulip Hinge Drive', 'Lindenfold', 'Missouri', '65101', 'Silver Mulch Gardens', 'irrigation technician', 'Station Hill', 'Please confirm the dimensions of the doors.'],
  ['Olia Fensell', 'Glass Feather Road', 'Reedglen', 'Georgia', '30601', 'Blue Rafter Models', 'model maker', 'Mint Terrace', 'I prefer an apartment with natural light.'],
  ['Devra Sollan', 'Hollow Spindle Court', 'Peatwick', 'Oklahoma', '74012', 'Scarlet Thread Archive', 'archivist', 'Old Trolley Park', 'I can bring references to the viewing.'],
  ['Iven Warril', 'Meadow Latch Street', 'Ashen Ford', 'Wyoming', '82001', 'Pearl Thistle Assembly', 'production planner', 'Stonebridge Green', 'I need a closet by the front door.'],
  ['Tula Brannit', 'Spruce Locket Drive', 'Waxwing Reach', 'Arkansas', '72703', 'Indigo Crate Company', 'inventory clerk', 'Lake Passage', 'Please email the pet policy.'],
  ['Pavo Endrel', 'Mint Shuttle Lane', 'Thornfold', 'Texas', '75080', 'Cinnabar Bell Works', 'instrument maker', 'Aspen Court', 'I would like to tour after lunch.'],
  ['Fenna Ryvett', 'Thistle Spout Road', 'Fernwake', 'Alabama', '35801', 'Rose Hinge Design', 'drafter', 'Dockside Green', 'A separate dining space would help.']
];

const pets = [
  'one indoor cat', 'a small terrier', 'two parakeets', 'a lop-eared rabbit',
  'a senior beagle', 'a calico cat', 'two guinea pigs', 'a miniature poodle',
  'a pair of finches', 'a tabby cat', 'a goldfish', 'one greyhound', 'a house rabbit'
];

function profileAt(i) {
  const [name, road, city, state, zip, employer, job, area, comments] = profiles[i];
  const group = Math.floor(i / 4);
  const hasPets = (group + i % 4) % 2 === 0;
  const pad = number => String(number).padStart(2, '0');
  return {
    id: i < 24 ? 1001 + i : 991 + i - 24,
    name, city, state, zip, employer, job, area, comments,
    street: (117 + i * 23) + ' ' + road,
    email: name.toLowerCase().replace(' ', '.') + '@example.com',
    phone: '202-555-01' + pad(i),
    born: (1972 + (i * 7) % 30) + '/' + pad(1 + i * 5 % 12) + '/' + pad(1 + i * 7 % 27),
    move: '2027/' + pad(1 + i * 7 % 12) + '/' + pad(1 + i * 11 % 27),
    income: 4260 + i * 157,
    tenure: (2 + i * 5 % 17) + (i % 3 === 0 ? ' years' : ' months'),
    term: [6, 12, 24][(group + i % 4) % 3] + ' months',
    rent: 1125 + i * 43,
    hasPets,
    petDetails: hasPets ? pets[Math.floor(i / 2)] : 'No pets'
  };
}

const narratives = [
  ['applicant-email', p => [
    'Hello, I am ' + p.name + '. My current address is ' + p.street + ', ' + p.city + ', ' + p.state + ' ' + p.zip + '. I was born on ' + p.born + '. Please use ' + p.email + ' or ' + p.phone + ' to reach me.',
    'I hope to move on ' + p.move + ' and stay for ' + p.term + '. My first choice is ' + p.area + ', and I can pay up to $' + p.rent + ' per month.',
    'I work for ' + p.employer + ' as a ' + p.job + '. I have been there for ' + p.tenure + ', earning $' + p.income + ' per month. ' + (p.hasPets ? 'I will be bringing ' + p.petDetails + '.' : 'For the pet description please put "No pets".'),
    'My additional comment is: "' + p.comments + '"'
  ].join('\n\n')],
  ['intake-note', p => [
    'Intake call regarding ' + p.area + '. The applicant requested a ' + p.term.split(' ')[0] + '-month lease beginning ' + p.move + '. They set their rent ceiling at USD ' + p.rent + ' a month.',
    'The caller gave their full name as ' + p.name + ' and their birth date as ' + p.born + '. Their mailing address is ' + p.street + ' in ' + p.city + ', ' + p.state + ', ZIP ' + p.zip + '.',
    'They reported earning USD ' + p.income + ' each month as a ' + p.job + ' at ' + p.employer + ', where they have worked for ' + p.tenure + '. ' + (p.hasPets ? 'They confirmed they have pets and described them as "' + p.petDetails + '".' : 'They answered no to the pet question and gave the description "No pets".'),
    'Callback number ' + p.phone + '. Reply address ' + p.email + '. Their closing comment was "' + p.comments + '"'
  ].join('\n\n')],
  ['cover-letter', p => [
    'Dear leasing office,',
    'For the past ' + p.tenure + ' I have been a ' + p.job + ' with ' + p.employer + '. My monthly income is $' + p.income + '. I am looking for a home in ' + p.area + ' for ' + p.term + ' starting ' + p.move + '. My monthly rent budget tops out at $' + p.rent + '.',
    'My date of birth is ' + p.born + '. I currently live at ' + p.street + ', ' + p.city + ', ' + p.state + ' ' + p.zip + '. ' + (p.hasPets ? 'My pet description for the application is "' + p.petDetails + '".' : 'I have no animals; "No pets" is my pet description.'),
    'Please enter my comment as written: "' + p.comments + '" You can reach me by telephone at ' + p.phone + ' or by email at ' + p.email + '.',
    'Sincerely,\n' + p.name
  ].join('\n\n')],
  ['interview', p => [
    'Who will be applying, and how should we contact you?\nMy name is ' + p.name + '. You can call ' + p.phone + ' or write to ' + p.email + '. My birth date is ' + p.born + '.',
    'What is your work and housing situation?\nI am a ' + p.job + ' at ' + p.employer + ' and have been there for ' + p.tenure + '. I make $' + p.income + ' a month. I live at ' + p.street + ' in ' + p.city + ', ' + p.state + ', ZIP ' + p.zip + '.',
    'What are you looking for?\nI would like ' + p.area + '. I can pay $' + p.rent + ' a month at most and want to move on ' + p.move + ' for a term of ' + p.term + '.',
    'Any pets?\n' + (p.hasPets ? 'Yes, ' + p.petDetails + '.' : 'No pets.'),
    'Anything else for your application?\n' + p.comments
  ].join('\n\n')]
];

function getFollowupCases() {
  return profiles.map((_, i) => {
    const p = profileAt(i);
    const [template, render] = narratives[i % narratives.length];
    return {id: p.id, document: render(p), template};
  }).sort((a, b) => a.id - b.id);
}

// Only grading and oracle tests consume this representation. Episode requests use
// the text from getFollowupCases() and the browser's public form observation.
function getFollowupReferences() {
  return new Map(profiles.map((_, i) => {
    const p = profileAt(i);
    return [p.id, {
      'Full Name': p.name, 'Email Address': p.email, 'Phone Number': p.phone,
      'Date of Birth': p.born, 'Street Address': p.street, 'City': p.city,
      'State': p.state, 'ZIP Code': p.zip, 'Current Employer': p.employer,
      'Job Title': p.job, 'Monthly Income (USD)': p.income, 'Length of Employment': p.tenure,
      'Preferred Move-in Date': p.move, 'Preferred Lease Term': p.term,
      'Maximum Monthly Rent (USD)': p.rent, 'Preferred Area': p.area,
      'Do you have any pets?': p.hasPets ? 'Yes' : 'No',
      'If yes, please describe your pets': p.petDetails, 'Additional Comments': p.comments
    }];
  }).sort(([a], [b]) => a - b));
}

module.exports = {getFollowupCases, getFollowupReferences};
