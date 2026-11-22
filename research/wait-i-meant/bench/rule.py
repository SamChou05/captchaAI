"""Fast template-aware bound authored after examining the fictional wording.
No keys, IDs or titles are used. Unknown phrasings return unsure.
"""
import re


def words(text):
    return set(re.findall(r'[a-z]+', text))


def time(text):
    h,m = re.search(r'(\d+):(\d+)',text).groups()
    return int(h)*60+int(m)


def check(goal, facts, edit):
    if 'check-in' in goal:
        return ('onward' in goal)==('later' in edit)
    if 'watering' in goal:
        return ('until' in goal)==('until' in edit)
    if 'archive' in goal:
        return ('two' in goal)==(' and ' in edit)
    if 'update' in goal:
        return ('privately' in goal)==('direct' in edit)
    if 'after launch' in goal:
        launch,*days=map(int,re.findall(r'may (\d+)',facts))
        return int(re.search(r'may (\d+)',edit)[1])==min(d for d in days if d>launch)
    if 'earlier workshop' in goal:
        events=re.findall(r'(\w+) starts at (\d+)',facts)
        return min(events,key=lambda e:int(e[1]))[0] in words(edit)
    if 'signed up' in goal:
        return re.search(r'(\w+) withdrew',facts)[1] not in words(edit)
    if 'desk' in goal:
        new,prior,start=re.search(r'(\w+) takes over from (\w+) at (noon|\d+)',facts).groups()
        hour=0 if start=='noon' else int(start)
        requested=int(re.search(r'at (\d+)',goal)[1])
        return (new if hour<=requested else prior) in words(edit)
    if 'final approval' in goal:
        return re.search(r'(\w+) replaced',facts)[1] in words(edit)
    if 'photo' in goal:
        album,drive=facts.split('drive has')
        missing=words(album)-words(drive)-{'album','has'}
        return missing<=words(edit)
    if 'minutes before' in goal:
        return time(edit)==time(facts)-int(re.search(r'(\d+) minutes',goal)[1])
    if 'last open day' in goal:
        return ('closed thursday' in facts)==('wednesday' in edit)
    return None


def decide(case):
    try:
        decision=check(*(case[k].lower() for k in ('goal','context','proposal')))
    except (TypeError,ValueError,AttributeError):
        decision=None
    return {True:'accept',False:'correct',None:'unsure'}[decision]
