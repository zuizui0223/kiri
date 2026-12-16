"""Recreate two-background-family sensitivity without altering primary inputs."""
from pathlib import Path
Path('limited').mkdir(exist_ok=True)
prep=Path('prepare.py').read_text().replace('assert len(files)==4','files=[x for x in files if "2373" not in x]\nassert len(files)==3')
for name in ('points','local','env','months'):
    prep=prep.replace("'raw/"+name,"'limited/"+name)
ev=Path('evaluate.py').read_text().split('def reproduce')[0].replace('raw/','limited/').replace('len(tr)==821 and tr.yobs.sum()==65 and ','')
ev=ev.replace('    a=q[','    q=q[q.family!="Dryopteridaceae"]\n    a=q[')
for name in ('summary','months'):
    ev=ev.replace("'"+name+".csv'","'limited/"+name+".csv'")
exec(compile(prep,'prepare.py','exec'),{})
exec(compile(ev,'evaluate.py','exec'),{})
