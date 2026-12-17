from local import data,augment,fit,coord,haversine_distances,np,pd
train=data('regionaltest',16620115927,augment)
test=data('regional',16618562655,augment)
dist=haversine_distances(coord(train),coord(test)).min(1)*6371
pool=train[(dist>=100)&~train.STATION.isin(test.STATION)]
print(len(pool),len(test),flush=True)
assert len(pool)>100
test['transfer_block']=np.floor(test.LONGITUDE/2).astype(int).astype(str)+':'+np.floor(test.LATITUDE/2).astype(int).astype(str)
df=pd.concat([fit(pool,test,r,'reverse2024') for r in ['day','night']],ignore_index=True)
cols=pd.read_csv('local.csv',nrows=0).columns
df[cols].to_csv('reverse.csv',index=False)
df.groupby('STATION')[['LATITUDE','LONGITUDE']].median().to_csv('reverse_locations.csv')
