"""Conservative reference-aware extractive scoring in source-word coordinates."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
import calendar
import re

FIELDS=('Full Name','Email Address','Phone Number','Date of Birth','Street Address','City','State','ZIP Code',
        'Current Employer','Job Title','Monthly Income (USD)','Length of Employment','Preferred Move-in Date',
        'Preferred Lease Term','Maximum Monthly Rent (USD)','Preferred Area','Do you have any pets?',
        'If yes, please describe your pets','Additional Comments')
OPTIONS={13:('6 Months','12 Months','24 Months'),16:('No','Yes')}
UNITS=re.compile(r'[^\W_]+')
MONTHS={s.casefold():i for i in range(1,13) for s in (calendar.month_name[i],calendar.month_abbr[i])}
MONTHS['sept']=9
MNAME='(?:'+'|'.join(sorted(MONTHS,key=len,reverse=True))+')'
NUMS={'a':1,'an':1,**dict(zip('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(),range(1,21)))}
for i,k in enumerate(('one','two','three','four'),1): NUMS['twenty '+k]=20+i
DURATION=re.compile(r'\b(?P<n>\d+|'+'|'.join(k.replace(' ',r'[ -]') for k in sorted(NUMS,key=len,reverse=True))+r')[ -]+(?P<u>months?|mos?|years?|yrs?)\b',re.I)
STATE_NAMES=('Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota Mississippi Missouri Montana Nebraska Nevada Ohio Oklahoma Oregon Pennsylvania Tennessee Texas Utah Vermont Virginia Washington Wisconsin Wyoming'.split()+
             ['New Hampshire','New Jersey','New Mexico','New York','North Carolina','North Dakota','Rhode Island','South Carolina','South Dakota','West Virginia','District of Columbia'])
STATE_ABBR='AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC'.split()
ROLE={
    3:r'\b(?:birth(?:day)?|born|dob)\b',
    12:r'\b(?:mov(?:e|ing)(?:[ -]in)?|occupancy|relocat(?:e|ing|ion)|(?:lease|tenancy) (?:start\w*|begin\w*))\b',
    10:r'\b(?:income|salary|earn\w*|compensation|paid|monthly pay)\b',
    14:r'\b(?:rent(?:al)?|budget|afford\w*|housing ceiling)\b',
    11:r'\b(?:employ\w*|work(?:ing|ed)?|tenure|position|role|job|career|held)\b',
    13:r'\b(?:lease|leasing|term|tenancy)\b',
    7:r'\b(?:zip(?:\s*code)?|postal(?:\s*code)?|postcode)\b',
}
COMPETITORS={3:[12],12:[3],10:[14],14:[10],11:[13],13:[11],7:[10,14]}
ANIMAL=r'(?:pets?|animals?|cats?|dogs?|kittens?|pupp(?:y|ies)|terriers?|rabbits?|parakeets?|beagles?|birds?|finch(?:es)?|fish|goldfish|poodles?|guinea pigs?|greyhounds?|hamsters?|retrievers?|lizards?|turtles?|tabb(?:y|ies))'
NEG_PET=re.compile(r'\b(?:no (?:household )?(?:pets?|animals?)|(?:do(?:es)? not|don[’\x27]t|doesn[’\x27]t) (?:have|own|keep|bring)(?: any| a)? '+ANIMAL+r'|without (?:any )?(?:pets?|animals?)|pet[- ]free|pets?\s*[:=]\s*no)\b',re.I)
POS_PET=re.compile(r'\b(?:pets?\s*[:=]\s*yes|(?:have|has|owns?|keeps?|bringing|household includes|pets?\s*[:=])(?:[ ,:;-]+[\w-]+){0,4}[ ,:;-]+'+ANIMAL+r')\b',re.I)


class Document:
    def __init__(self,text):
        self.text=text
        words=list(re.finditer(r'\S+',text))
        self.words=[m.group() for m in words]
        self.starts=[m.start() for m in words]; self.ends=[m.end() for m in words]
        self.units=[(m.group().casefold(),m.start(),m.end()) for m in UNITS.finditer(text)]
        self.cues={i:[(m.start(),m.end()) for m in re.finditer(pattern,text,re.I)] for i,pattern in ROLE.items()}

    def word_range(self,chars):
        a,b=chars
        return (bisect_right(self.ends,a),bisect_left(self.starts,b))

    def near(self,value,cue):
        # Don't attach a cue across a clear clause stop or distant paragraph.
        left,right=sorted((value,cue))
        gap=self.text[left[1]:right[0]]
        if re.search(r'[;!?]|\.(?:\s|$)|\n\s*\n',gap): return None
        a,b=self.word_range(left);c,_=self.word_range(right)
        distance=max(0,c-b)
        return distance if distance<=6 else None

    def phrase(self,value):
        target=[w.casefold() for w in UNITS.findall(value)]
        if not target:return []
        return [(self.units[i][1],self.units[i+len(target)-1][2]) for i in range(len(self.units)-len(target)+1)
                if [r[0] for r in self.units[i:i+len(target)]]==target]


@dataclass
class Evidence:
    ranges: list
    eligible_anchors: int
    raw_anchors: int
    flagged: int
    status: str


def parse_date(raw):
    m=re.fullmatch(r'(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})',raw)
    if m:
        try:return date(*map(int,m.groups()))
        except ValueError:pass
    return None


def date_candidates(text,target):
    items=[];ambiguous=[]
    if not target:return items,ambiguous
    for m in re.finditer(r'(?<!\w)\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?!\w)',text):
        if parse_date(m.group())==target:items.append(m.span())
    for m in re.finditer(r'(?<!\w)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\w)',text):
        a,b,y=map(int,m.groups())
        if y!=target.year or (target.month,target.day) not in ((a,b),(b,a)):continue
        (ambiguous if a<=12 and b<=12 and a!=b else items).append(m.span())
    pats=[r'\b('+MNAME+r')\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,|\s)\s*(\d{4})\b',
          r'\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?('+MNAME+r')\.?(?:,|\s)\s*(\d{4})\b']
    for idx,pat in enumerate(pats):
        for m in re.finditer(pat,text,re.I):
            name,day,y=m.groups() if idx==0 else (m[2],m[1],m[3])
            if (int(y),MONTHS[name.casefold()],int(day))==(target.year,target.month,target.day): items.append(m.span())
    return items,ambiguous


def duration_value(m):
    n=m['n'].casefold().replace('-',' ')
    return (int(n) if n.isdigit() else NUMS[n])*(12 if m['u'].casefold().startswith(('y','yr')) else 1)


def merge(ranges):
    out=[]
    for a,b in sorted(ranges):
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out


def qualify(doc,index,anchor):
    own=list(doc.cues[index])
    if index==7:
        # State name or uppercase two-letter abbreviation immediately before ZIP.
        region=doc.text[max(0,anchor[0]-35):anchor[0]]
        named=r'(?i:\b(?:'+'|'.join(STATE_NAMES)+r'))'
        abbrev=r'\b(?:'+'|'.join(STATE_ABBR)+')'
        m=re.search('('+named+'|'+abbrev+r')[,\s]*$',region)
        if m:own.append((anchor[0]-len(region)+m.start(1),anchor[0]-len(region)+m.end(1)))
    def eligible(cues):
        return [(d,c) for c in cues if (d:=doc.near(anchor,c)) is not None]
    mine=eligible(own)
    if not mine:return []
    best=min(d for d,_ in mine)
    rivals=eligible([c for f in COMPETITORS[index] for c in doc.cues[f]])
    if rivals and min(d for d,_ in rivals)<=best:return []
    return [(min(c[0],anchor[0]),max(c[1],anchor[1])) for d,c in mine if d==best]


def evidence(doc,index,target):
    raw=str(target).strip();text=doc.text
    if not raw:return Evidence([],0,0,0,'empty-reference')
    flags=[];role=index in ROLE
    if index==1:
        anchors=[m.span() for m in re.finditer(r'(?<![\w@.+-])'+re.escape(raw)+r'(?![\w@+-]|\.[a-z])',text,re.I)]
    elif index==2:
        parts=re.split(r'(?:ext(?:ension)?\.?|x)\s*(?=\d)',raw,flags=re.I)
        digits=re.sub(r'\D','',parts[0])
        if len(digits)<7: anchors=[]
        else:
            pat=r'(?<![\w-])'+r'[()\s.+-]*'.join(digits)
            if len(parts)>1:pat+=r'\s*(?:x|ext(?:ension)?\.?)\s*'+re.escape(re.sub(r'\D','',parts[1]))
            else:pat+=r'(?!\s*(?:x|ext\.?)[ ]*\d)'
            anchors=[m.span() for m in re.finditer(pat+r'(?![\w-])',text,re.I)]
    elif index in (3,12):
        anchors,flags=date_candidates(text,parse_date(raw))
    elif index==7:
        anchors=[m.span() for m in re.finditer(r'(?<![\w$-])'+re.escape(raw)+r'(?![\w-])',text)]
    elif index in (10,14):
        anchors=[]
        try:amount=Decimal(raw.replace(',','').replace('$',''))
        except InvalidOperation:amount=None
        number=r'(?<![\w/.-])(?:\$\s*)?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\w|[.,/-]\d)'
        for m in re.finditer(number,text):
            if Decimal(m[1].replace(',',''))==amount:anchors.append(m.span())
    elif index in (11,13):
        ref=DURATION.fullmatch(raw);anchors=[]
        if ref:
            anchors=[m.span() for m in DURATION.finditer(text) if duration_value(m)==duration_value(ref)]
        else: anchors=doc.phrase(raw)
    elif index==16 or (index==17 and raw.casefold() in ('no pets','none','no')):
        negative=(index==17 or raw.casefold()=='no')
        neg=[m.span() for m in NEG_PET.finditer(text)]
        pos=[m.span() for m in POS_PET.finditer(text)
             if not any(m.start()<b and a<m.end() for a,b in neg)
             and not re.search(r'\b(?:not|no|never|without|restriction\w*|policy|allerg\w*|question\w*|concern\w*)\b',m.group(),re.I)
             and not re.search(r"(?:\bnot|never|without|don[’']t|doesn[’']t)(?: +\w+){0,3}\s*$",text[max(0,m.start()-36):m.start()],re.I)]
        anchors=neg if negative else pos
        flags=[m.span() for m in re.finditer(r'\bno\b' if negative else r'\byes\b',text,re.I) if not any(a<=m.start()<b for a,b in anchors)]
    else:
        anchors=doc.phrase(raw)
    ranges=set();eligible=0
    for a in set(anchors):
        qualified=qualify(doc,index,a) if role else [a]
        if qualified:
            eligible+=1;ranges.update(doc.word_range(c) for c in qualified)
        else:flags.append(a)
    status='eligible' if ranges else 'lookalike-without-qualified-evidence' if flags else 'no-supported-source-span'
    return Evidence(sorted(ranges),eligible,len(set(anchors)),len(set(flags)),status)


def supports(e,ranges):
    return any(a<=s and t<=b for a,b in ranges for s,t in e.ranges)


def oracle(evidence_set,budget):
    # Any supported value needs a whole evidence span within one excerpt. For
    # up to two fields the least-cost witness is thus one span per supported
    # field (or the same span for both), over all permitted occurrences.
    from itertools import product
    choices=[[None,*e.ranges] for e in evidence_set]
    best=[];key=(0,0,())
    for pair in product(*choices):
        out=merge([r for r in pair if r is not None])
        length=sum(b-a for a,b in out)
        if length>budget:continue
        count=sum(supports(e,out) for e in evidence_set)
        rank=(-count,length,tuple(out))
        if rank<key:best=out;key=rank
    return best
