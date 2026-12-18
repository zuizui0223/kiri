from fusion_fetch import *
YRS=[2012,2016,2019,2018,2020,2021,2022]
def count(file):
    s,y=file.stem.split('_')
    assert file.exists(),file
    a=read(s,int(y))
    np.save(file.with_suffix('.npy'),a if a is not None else np.zeros((24,3)))
if __name__=='__main__':
 for y in YRS:
    for s in S:
        count(Path(f'{s}_{y}.csv'))
