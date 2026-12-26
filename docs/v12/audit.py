"""Run in the extracted V1.2 directory with Python, NumPy, SciPy, GDAL and Matplotlib."""
from osgeo import gdal
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import csv
gdal.UseExceptions()
d=gdal.Open("kiri_slope_cloud_500m.tif")
q=gdal.Open("kiri_slope_cloud_500m_quality.tif")
assert d.GetGeoTransform()==q.GetGeoTransform()
assert d.GetProjection()==q.GetProjection()
def read(i,name):
    band=d.GetRasterBand(i)
    assert band.GetDescription()==name and band.GetScale()==.0001
    a=band.ReadAsArray().astype('float32')
    a[a==band.GetNoDataValue()]=np.nan
    return a/100
a=read(1,"warm")
b=read(16,"warm_corrected")
h=read(15,"warm_high")
mask=(q.GetRasterBand(1).ReadAsArray()==1)&np.isfinite(a+b+h)
x,y=a[mask],b[mask]
def upper(v):return v>=np.quantile(v,.75)
top=upper(x)
print("N, median warm %, median conditional %, median paired change pp, percent hidden >=50, rank correlation, top quartile retained %")
print(len(x),np.median(x),np.median(y),np.median(y-x),100*(h[mask]>=50).mean(),spearmanr(x,y).statistic,100*upper(y)[top].mean())
out=gdal.GetDriverByName('GTiff').Create("kiri_v12_sensitivity.tif",d.RasterXSize,d.RasterYSize,3,gdal.GDT_Float32,options=['TILED=YES','COMPRESS=DEFLATE','PREDICTOR=3'])
out.SetGeoTransform(d.GetGeoTransform())
out.SetProjection(d.GetProjection())
for i,(name,data) in enumerate([("warm_percent",a),("upper_cloud_percent",h),("conditional_minus_warm_pp",b-a)],1):
    band=out.GetRasterBand(i)
    band.SetDescription(name)
    band.SetNoDataValue(-9999)
    band.WriteArray(np.where(mask,data,-9999))
out.FlushCache()
out=None
gt=d.GetGeoTransform()
with open('sensitivity_by_cell.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['lat_sw','lon_sw','paired_pixels','median_warm_pct','median_conditional_pct','median_change_pp','spearman'])
    for row in csv.DictReader(open('validation_500m_cells.csv')):
        lat,lon=int(row['lat']),int(row['lon'])
        i,j=round((lat+1-gt[3])/gt[5]),round((lon-gt[0])/gt[1])
        sl=np.s_[i:i+200,j:j+200]
        u,v=a[sl][mask[sl]],b[sl][mask[sl]]
        if len(u)>1:w.writerow([lat,lon,len(u),*[round(float(z),4) for z in [np.median(u),np.median(v),np.median(v-u),spearmanr(u,v).statistic]]])
cmap=LinearSegmentedColormap.from_list("cloud",["#c1dcd8","#68b9ad","#187b88","#274979","#322351"])
fig,axes=plt.subplots(1,2,figsize=(12,6.2),facecolor="#f6f8f8")
for ax,data,title,sub in zip(axes,[a,b],["All valid observations","Upper cloud excluded"],["warm   /   Upper cloud counts as no visible low cloud","warm_corrected   /   Upper-cloud observations excluded"]):
    ax.set_facecolor("#f6f8f8")
    im=ax.imshow(data,extent=(122,147,24,46),aspect=1.19,cmap=cmap,vmin=0,vmax=60,interpolation='nearest')
    ax.set_axis_off()
    ax.text(.01,.98,title,fontsize=15,color='#142b43',weight='bold',transform=ax.transAxes,va='top')
    ax.text(.01,.91,sub,fontsize=9,color='#34516b',transform=ax.transAxes,va='top')
    ax.text(.01,.845,'Himawari-8/9   ·   May–October',fontsize=9,color='#34516b',transform=ax.transAxes,va='top')
fig.subplots_adjust(left=.015,right=.985,top=.99,bottom=.13,wspace=.02)
cb=fig.colorbar(im,cax=fig.add_axes([.23,.086,.54,.021]),orientation='horizontal',extend='max',ticks=[0,10,20,30,40,50,60])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=9,length=2)
fig.text(.5,.012,'Daytime low-cloud frequency (%)    /    kiri slope cloud V1.2    ·    500 m grid',ha='center',fontsize=10,color='#142b43')
fig.savefig('comparison.jpg',dpi=135,pil_kwargs={'quality':89,'optimize':True})
