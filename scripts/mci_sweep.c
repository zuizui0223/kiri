/* Inputs are non-overlapping contiguous arrays. Heights increase within each column's target window. */
#include <stdint.h>
void sweep(int64_t n,int64_t levels,const float *h,const float *c,const int64_t *off,
           const float *z,const uint8_t *ok,const uint8_t *night,const uint8_t *dry,
           double *all,double *clear,int32_t *below,int32_t *above){
    for(int64_t k=0;k<n;k++){
        if(!ok[k])continue;
        int64_t j=levels-1,base=night[k]*off[n];
        for(int64_t i=off[k];i<off[k+1];i++){
            int64_t a=base+i;
            while(j>=0 && h[j*n+k]<z[i])--j;
            if(j<0){above[a]++;continue;}
            float v;
            if(j==levels-1){below[a]++;v=c[j*n+k];}
            else {
                int64_t u=j*n+k,l=u+n;
                v=c[l]+(c[u]-c[l])*(z[i]-h[l])/(h[u]-h[l]);
            }
            all[a]+=v;
            if(dry[k])clear[a]+=v;
        }
    }
}
