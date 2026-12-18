from hours_fetch import *
add=['47610099999','47639099999','47709099999']
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(fetch,[(s,y) for s in add for y in years+extra]))
