// Earth Engine Code Editor. Per-overpass exploratory features, NOT fog labels.
// Central Honshu pilot AOI; modify before exporting. No cloud mask.
var aoi = ee.Geometry.Rectangle([138.55, 36.85, 138.95, 37.18]);
var start = '2024-06-01', end = '2024-07-01';
var dem = ee.Image('USGS/SRTMGL1_003').select('elevation');
var terrain = ee.Terrain.products(dem);
var tpi = dem.subtract(dem.focalMean({radius: 500, units: 'meters'})).rename('tpi_500m');
var s2 = ee.ImageCollection('COPERNICUS/S2_HARMONIZED')
    .filterBounds(aoi).filterDate(start, end).sort('system:time_start');
print('Overpasses (granules, not unique times)', s2.size());
var features = function(img) {
  var r = img.select(['B2','B3','B4','B8','B11','B12','B10']).multiply(0.0001)
      .rename(['blue','green','red','nir','swir1','swir2','cirrus']);
  var vis = r.select(['blue','green','red']).reduce(ee.Reducer.mean()).rename('vis_mean');
  var ndsi = r.normalizedDifference(['green','swir1']).rename('ndsi');
  var ndvi = r.normalizedDifference(['nir','red']).rename('ndvi');
  var ratio = r.select('swir1').divide(vis.max(0.0001)).rename('swir1_vis');
  return r.addBands([vis,ndsi,ndvi,ratio,dem.rename('elev_m'),
    terrain.select(['slope','aspect']),tpi]).toFloat().copyProperties(img,['system:time_start']);
};
var items = s2.toList(12);
var n = Math.min(s2.size().getInfo(),12);
Map.centerObject(aoi,10);
if (n > 0) {
  Map.addLayer(features(ee.Image(items.get(0))), {bands:['red','green','blue'],min:0,max:0.35},'TOA');
}
for (var i=0;i<n;i++) {
  var scene = ee.Image(items.get(i));
  var id = scene.get('system:index').getInfo();
  Export.image.toDrive({image:features(scene).unmask(-9999), description:'kiri_s2_'+id,
    folder:'kiri_s2',region:aoi,crs:'EPSG:32654',scale:20,maxPixels:1e9,
    fileFormat:'GeoTIFF',formatOptions:{noData:-9999}});
}
// 60m cirrus and 30m DEM remain coarse-support covariates on the output grid.
// Snow, bright surfaces, shadows and elevated cloud must be separate classes or uncertain.
