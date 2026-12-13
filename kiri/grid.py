"""Versioned geographic tiles. Grid spacing is angular, not constant metres."""
import math
def tile_spec(west,south,arcseconds=3):
    if not isinstance(west,int) or not isinstance(south,int) or not -180<=west<180 or not -90<=south<90:
        raise ValueError("integer one-degree tile origin required")
    if arcseconds not in (1,3):raise ValueError("only 1/3 arcsecond grid supported")
    n=3600//arcseconds;d=arcseconds/3600
    name=f"{'N' if south>=0 else 'S'}{abs(south):02d}{'E' if west>=0 else 'W'}{abs(west):03d}"
    return {"id":name,"crs":"EPSG:4326","width":n,"height":n,
            "bounds":(west,south,west+1,south+1),"resolution_deg":d,
            "transform":(d,0,west,0,-d,south+1),"registration":"pixel_area"}

def locate(lon,lat,arcseconds=3):
    if not math.isfinite(lon) or not math.isfinite(lat) or not -90<=lat<90:
        raise ValueError("invalid coordinate; exact north pole is outside half-open indexing")
    lon=(lon+180)%360-180
    w,s=math.floor(lon),math.floor(lat)
    spec=tile_spec(w,s,arcseconds);n=spec["width"]
    # Lower-inclusive geographic bounds; boundary point belongs to northern tile.
    col=min(n-1,max(0,math.floor((lon-w)*n)))
    row=n-1-min(n-1,max(0,math.floor((lat-s)*n)))
    return spec["id"],row,col
