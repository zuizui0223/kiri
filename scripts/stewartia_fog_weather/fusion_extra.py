from fusion_counts import *
years=[2015,2017]
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(fetch,[(s,y) for y in years for s in S]))
 for y in years:
    for s in S:count(Path(f'{s}_{y}.csv'))
