from realfog import parse_isd
import pandas as pd

for text in ["", "DATE,VIS\n", "DATE,VIS\n2020-01-01T03:20:00,100\n", "DATE,TMP\n2020-01-01T03:00:00,10\n"]:
    assert parse_isd(text, "test") is None
for v in ["", "800", "999999,1", "800,2", "-1,1"]:
    assert pd.isna(parse_isd(f'DATE,VIS\n2020-01-01T03:00:00,"{v}"\n',"s").vis.iloc[0])
d = parse_isd('DATE,VIS,TMP\n2020-01-01T23:55:00,"000800,1,N,1","+0080,1"\n2020-01-02T00:05:00,"001000,5,N,1","+9999,9"\n',"s")
assert d.vis.tolist()==[800,1000] and d.t.eq(pd.Timestamp("2020-01-02")).all()
assert d.tt.iloc[0]==8 and pd.isna(d.tt.iloc[1]) and d.td.isna().all()
print("ISD edge cases passed")
