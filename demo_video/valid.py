"""OK/BAD: 컴퓨터가 정상 속도로 돌았는가 (주행 결과는 보지 않는다).
기준: rtf 중앙값 > 0.93, 하위 10% > 0.88, 위치 지연 최대 < 150 ms, PF 튐 < 1.5 m"""
import sys, json, glob, numpy as np
d = sys.argv[1]
try:
    r = [x['rtf'] for x in json.load(open(d + '/rtf.json'))]
    e = json.load(open(sorted(glob.glob(d + '/loc_eval_*.json'))[0]))
    med, p10, age = np.median(r), np.percentile(r, 10), e['drive']['age_ms']['max']
    jump = e['pf']['max_jump']
    ok = med > .93 and p10 > .88 and age < 150 and jump < 1.5
    print('OK' if ok else 'BAD', 'rtf', round(med, 3), round(p10, 3), 'age_ms', round(age), 'jump', round(jump, 2))
except Exception as x:
    print('BAD', repr(x))
