// Liquid-only parcel, dry-reference pressure, monodisperse diffusional growth.
// Caller supplies contiguous arrays. Inputs use SI, x in m and y=r^2 in um^2.
#include <algorithm>
#include <cmath>
using namespace std;
namespace {
constexpr double cp=1004., gamma_d=9.80665/cp, exponent=cp/287.05;
constexpr double lambda=2.5e6/cp, eps=.622;
inline double es(double T){return 611.2*exp(17.67*(T-273.15)/(T-29.65));}
inline double ql(double y,double fac){return fac*y*sqrt(y);}
inline double pressure(double td,double p,double T){return p*pow(td/T,exponent);}
inline double rh(double l,double td,double pres,double rt){
    const double rv=rt-l;
    return pres*rv/((eps+rv)*es(td+lambda*l));
}
inline double exact(double temp,double pres,double rt,double guess){
    double T=temp-guess*gamma_d;
    const double a=log(pres*rt/((eps+rt)*611.2));
    for(int i=0;i<4;i++){
        const double v=a+exponent*log(T/temp)-17.67*(T-273.15)/(T-29.65);
        T-=v/(exponent/T-17.67*243.5/((T-29.65)*(T-29.65)));
    }
    return (temp-T)/gamma_d;
}
}
extern "C" void run_lee(int n,int nodes,const double* z,const double* air,
                         double N,double microG,double maxdt,int onlyridge,
                         double* output,double* series){
    const double fac=(4./3.)*3.141592653589793*1e-15*N;
    const double ds=5000./(nodes-1);
    for(int j=0;j<n;j++){
        const double *h=z+j*nodes,*a=air+j*5;
        double *o=output+j*16;
        double T=a[0],p=a[1],rt=a[2]/(1.-a[2]),U=a[3],D=exact(T,p,rt,a[4]);
        double cut=h[0]+D;
        int up=0,last=-1;
        double lastx=-1,top=h[0];
        for(int i=1;i<nodes;i++){
            top=max(top,h[i]);
            if(h[i-1]<cut&&h[i]>=cut)up++;
            if(h[i-1]>=cut&&h[i]<cut){
                last=i;lastx=ds*((i-1)+(h[i-1]-cut)/(h[i-1]-h[i]));
            }
        }
        bool ridge=(up>0 && h[nodes-1]<cut);
        o[0]=D;o[1]=up;o[2]=cut-h[nodes-1];o[3]=top-cut;
        o[4]=ridge?5000-lastx:0.;
        o[5]=T-gamma_d*(top-h[0]);
        if(up==0||(onlyridge&&!ridge))continue;
        double y=0.,qmax=0.,end=0.,total_after=0.,cross_l=0.,minT=T;
        int formations=0;
        double drygap=0.,maxgap=0.;
        const int steps=max(1,(int)ceil(ds/(U*maxdt)));
        const double dt=ds/(U*steps);
        for(int i=1;i<nodes;i++){
            const double dz=h[i]-h[i-1];
            if(y==0. && max(h[i-1],h[i])<=cut){
                if(qmax>=1.e-5)drygap+=ds;
                minT=min(minT,T-gamma_d*(h[i]-h[0]));
                continue;
            }
            double td=T-gamma_d*(h[i-1]-h[0]);
            double pres=pressure(td,p,T);
            double l=ql(y,fac);
            double s=rh(l,td,pres,rt)-1.;
            for(int k=1;k<=steps;k++){
                double x=ds*(i-1+k*1./steps);
                td=T-gamma_d*(h[i-1]-h[0]+dz*(k*1./steps));
                pres=pressure(td,p,T);
                double predict=max(0.,y+2*microG*dt*s);
                const double s2=rh(ql(predict,fac),td,pres,rt)-1.;
                const double yn=max(0.,y+microG*dt*(s+s2));
                const double ln=ql(yn,fac);
                if(ln>rt+1e-12||!isfinite(yn)){o[14]=1.;break;}
                if(yn>0. && y==0.){formations++;maxgap=max(maxgap,drygap);drygap=0.;}
                if(y==0. && yn==0. && qmax>=1.e-5)drygap+=U*dt;
                if(ridge&&i==last&&x>=lastx&&x-U*dt<=lastx+1e-9)
                    cross_l=ql(max(0.,yn+(y-yn)*clamp((x-lastx)/(U*dt),0.,1.)),fac);
                if(y>0. && yn==0.){
                    const double frac=clamp(y/max(1e-30,-microG*dt*(s+s2)),0.,1.);
                    end=x-(1-frac)*U*dt;
                }
                y=yn;l=ln;s=rh(l,td,pres,rt)-1.;
                minT=min(minT,td+lambda*l);
                qmax=max(qmax,l);
            }
            if(series)series[j*nodes+i]=l*1000.;
        }
        if(ridge){
            // After the final downward crossing, y can decrease only.
            total_after=y>0.?5000.-lastx:max(0.,end-lastx);
        }
        o[6]=qmax*1000.;o[7]=ql(y,fac)*1000.;o[8]=cross_l*1000.;
        o[9]=total_after;o[10]=formations;o[11]=minT;o[15]=maxgap;
        if(ridge){
            // Exact integral of the interpolated path approximated at 4 midpoints/leg.
            double I=0.;
            for(int i=last;i<nodes;i++){
                double dx=i==last?ds*i-lastx:ds;
                double from=i==last?cut:h[i-1];
                for(int k=0;k<4;k++){
                    double level=from+(h[i]-from)*(k+.5)*.25;
                    double td=T-gamma_d*(level-h[0]);
                    I+=max(0.,1.-rh(0.,td,pressure(td,p,T),rt))*dx*.25/U;
                }
            }
            o[12]=I;o[13]=sqrt(2*microG*I);
        }
    }
}
