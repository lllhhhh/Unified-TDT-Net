// Google Earth Engine export script for Sentinel-1 GRD, Sentinel-2 L2A, and auxiliary layers (2022-2023).

var ACTIVE_SITE = 'ALL';

var START_DATE = '2022-01-01';
var END_DATE   = '2024-01-01';

var TARGET_S1_COUNT = 30;
var TARGET_S2_COUNT = 24;
var S2_BATCH_SIZE   = 8;
var S2_MIN_CLEAR_FRAC = 0.85;
var S1_MIN_VALID_FRAC = 0.95;

var SITES = {
  sundarbans_west: {
    name: 'sundarbans_west',
    bbox: [88.78, 22.08, 88.93, 22.22],
    crs: 'EPSG:32645',
    driveFolder: 'TDT_sundarbans_west'
  },
  gaoqiao_shankou: {
    name: 'gaoqiao_shankou',
    bbox: [109.68, 21.48, 109.81, 21.60],
    crs: 'EPSG:32649',
    driveFolder: 'TDT_gaoqiao_shankou'
  },
  maipo_futian: {
    name: 'maipo_futian',
    bbox: [113.97, 22.46, 114.07, 22.55],
    crs: 'EPSG:32650',
    driveFolder: 'TDT_maipo_futian'
  }
};

function sampleEvenly(ic, maxCount) {
  var sorted = ic.sort('system:time_start');
  var n = sorted.size();
  var list = sorted.toList(n);
  var k = ee.Number(n).min(maxCount);
  var indices = ee.Algorithms.If(
    k.lte(0),
    ee.List([]),
    ee.Algorithms.If(
      k.lte(1),
      ee.List([0]),
      ee.List.sequence(0, k.subtract(1)).map(function(i) {
        return ee.Number(i).multiply(n.subtract(1)).divide(k.subtract(1)).round().toInt();
      }).distinct()
    )
  );
  return ee.ImageCollection.fromImages(
    ee.List(indices).map(function(idx) {
      return ee.Image(list.get(idx));
    })
  );
}

function makeRoi(bbox) {
  return ee.Geometry.BBox(bbox[0], bbox[1], bbox[2], bbox[3]);
}

function computeRoiValidFraction(maskImg, roi, crs) {
  var stats = maskImg.rename('m').reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: roi,
    crs: crs,
    scale: 250,
    maxPixels: 1e7,
    tileScale: 4,
    bestEffort: true
  });
  return ee.Number(ee.Algorithms.If(stats.get('m'), stats.get('m'), 0));
}

function processAndExportS1(cfg, roi) {
  var roiArea = roi.area(100);
  var rawS1 = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(roi)
    .filterDate(START_DATE, END_DATE)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'));

  var taggedS1 = rawS1.map(function(img) {
    var dStr = ee.Date(img.get('system:time_start')).format('yyyy-MM-dd');
    var orbitKey = ee.String(img.get('orbitProperties_pass'))
      .cat('_R')
      .cat(ee.Number(img.get('relativeOrbitNumber_start')).format('%d'));
    return img.set({
      'date_str': dStr,
      'orbit_key': orbitKey,
      'orbit_date_key': orbitKey.cat('_').cat(dStr)
    });
  });

  var distinctOD = taggedS1.distinct(['orbit_date_key']);
  var joinedOD = ee.ImageCollection(
    ee.Join.saveAll('day_matches').apply(
      distinctOD,
      taggedS1,
      ee.Filter.equals({ leftField: 'orbit_date_key', rightField: 'orbit_date_key' })
    )
  );

  var geomScreened = joinedOD.map(function(repImg) {
    var col = ee.ImageCollection.fromImages(ee.List(repImg.get('day_matches')));
    var covFrac = col.geometry().intersection(roi, 100).area(100).divide(roiArea);
    return repImg.set('geom_cov_frac', covFrac);
  }).filter(ee.Filter.gte('geom_cov_frac', S1_MIN_VALID_FRAC));

  var orbitHist = ee.Dictionary(geomScreened.aggregate_histogram('orbit_key'));
  var orbitKeys = orbitHist.keys();
  var orbitCounts = orbitKeys.map(function(k) { return ee.Number(orbitHist.get(k)); });
  var maxCount = ee.Number(orbitCounts.reduce(ee.Reducer.max()));
  var bestOrbitKey = ee.String(orbitKeys.get(orbitCounts.indexOf(maxCount)));

  var singleOrbit = geomScreened
    .filter(ee.Filter.eq('orbit_key', bestOrbitKey))
    .map(function(repImg) {
      var col = ee.ImageCollection.fromImages(ee.List(repImg.get('day_matches')));
      var firstImg = ee.Image(col.sort('system:time_start').first());
      var mosaic = col.select(['VV', 'VH', 'angle']).mosaic();
      var validMask = mosaic.select('VV').mask().and(mosaic.select('VH').mask()).unmask(0);
      var validFrac = computeRoiValidFraction(validMask, roi, cfg.crs);
      return mosaic.set({
        'system:time_start': firstImg.get('system:time_start'),
        'system_index_first': firstImg.get('system:index'),
        'orbitProperties_pass': firstImg.get('orbitProperties_pass'),
        'relativeOrbitNumber_start': firstImg.get('relativeOrbitNumber_start'),
        'orbit_key': firstImg.get('orbit_key'),
        'roi_valid_frac': validFrac
      });
    })
    .filter(ee.Filter.gte('roi_valid_frac', S1_MIN_VALID_FRAC));

  var selected = sampleEvenly(singleOrbit, TARGET_S1_COUNT);
  var selList = selected.toList(TARGET_S1_COUNT);

  print('[' + cfg.name + '] S1 summary:', ee.Dictionary({
    orbit_hist: orbitHist,
    best_orbit: bestOrbitKey,
    selected_count: selected.size()
  }));

  var stackList = ee.List.sequence(0, selected.size().subtract(1)).map(function(i) {
    var idx = ee.Number(i).toInt();
    var img = ee.Image(selList.get(idx));
    var tag = ee.String('s1_').cat(idx.format('%02d'));
    var vv = img.select('VV').multiply(100).round().toInt16().unmask(-32768).rename(tag.cat('_VV'));
    var vh = img.select('VH').multiply(100).round().toInt16().unmask(-32768).rename(tag.cat('_VH'));
    return vv.addBands(vh).set('system:index', idx.format('%02d'));
  });
  var s1Stack = ee.ImageCollection.fromImages(stackList).toBands()

    .regexpRename('^[0-9]+_', '');

  var metaFeatures = ee.FeatureCollection(
    ee.List.sequence(0, selected.size().subtract(1)).map(function(i) {
      var idx = ee.Number(i).toInt();
      var img = ee.Image(selList.get(idx));
      var ts = ee.Number(img.get('system:time_start'));
      var tag = ee.String('s1_').cat(idx.format('%02d'));
      var angleStats = img.select('angle').reduceRegion({
        reducer: ee.Reducer.mean(),
        geometry: roi,
        scale: 500,
        maxPixels: 1e6,
        tileScale: 4,
        bestEffort: true
      });
      return ee.Feature(null, {
        site: cfg.name,
        scene_idx: idx,
        system_index: img.get('system_index_first'),
        time_start_ms: ts,
        utc_iso: ee.Date(ts).format("yyyy-MM-dd'T'HH:mm:ss"),
        orbit_pass: img.get('orbitProperties_pass'),
        rel_orbit: img.get('relativeOrbitNumber_start'),
        angle_mean: ee.Algorithms.If(angleStats.get('angle'), angleStats.get('angle'), -999),
        roi_valid_frac: img.get('roi_valid_frac'),
        band_vv: tag.cat('_VV'),
        band_vh: tag.cat('_VH'),
        scale_factor: 0.01,
        nodata: -32768
      });
    })
  );

  Export.image.toDrive({
    image: s1Stack.toInt16(),
    description: cfg.name + '_S1_stack',
    folder: cfg.driveFolder,
    fileNamePrefix: cfg.name + '_S1_stack',
    region: roi,
    scale: 10,
    crs: cfg.crs,
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF',
    formatOptions: { cloudOptimized: true, noData: -32768 }
  });

  Export.table.toDrive({
    collection: metaFeatures,
    description: cfg.name + '_S1_meta',
    folder: cfg.driveFolder,
    fileNamePrefix: cfg.name + '_S1_meta',
    fileFormat: 'CSV'
  });
}

var S2_BANDS = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'SCL'];

function processAndExportS2(cfg, roi) {
  var rawS2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate(START_DATE, END_DATE)

    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 65))
    .select(S2_BANDS);

  var withDate = rawS2.map(function(img) {
    return img.set('date_str', ee.Date(img.get('system:time_start')).format('yyyy-MM-dd'));
  });
  var distinctDays = withDate.distinct(['date_str']);
  var joinedDays = ee.ImageCollection(
    ee.Join.saveAll('day_matches').apply(
      distinctDays,
      withDate,
      ee.Filter.equals({ leftField: 'date_str', rightField: 'date_str' })
    )
  );

  var dailyMosaics = joinedDays.map(function(repImg) {
    var dayCol = ee.ImageCollection.fromImages(ee.List(repImg.get('day_matches')));
    var firstImg = ee.Image(dayCol.sort('system:time_start').first());
    var mosaic = dayCol.mosaic().select(S2_BANDS);

    var scl = mosaic.select('SCL');
    var clearMask = scl.eq(4).or(scl.eq(5)).or(scl.eq(6)).or(scl.eq(7))
      .and(mosaic.select('B4').mask())
      .unmask(0);
    var clearFrac = computeRoiValidFraction(clearMask, roi, cfg.crs);

    return mosaic.set({
      'date_str': repImg.get('date_str'),
      'system:time_start': firstImg.get('system:time_start'),
      'system_index_first': firstImg.get('system:index'),
      'solar_zenith': firstImg.get('MEAN_SOLAR_ZENITH_ANGLE'),
      'roi_clear_frac': clearFrac,
      'tile_count': dayCol.size()
    });
  }).filter(ee.Filter.gte('roi_clear_frac', S2_MIN_CLEAR_FRAC));

  var selected = sampleEvenly(dailyMosaics, TARGET_S2_COUNT);
  var selList = selected.toList(TARGET_S2_COUNT);

  var metaFeatures = ee.FeatureCollection(
    ee.List.sequence(0, selected.size().subtract(1)).map(function(i) {
      var idx = ee.Number(i).toInt();
      var img = ee.Image(selList.get(idx));
      var ts = ee.Number(img.get('system:time_start'));
      var batchId = idx.divide(S2_BATCH_SIZE).floor().toInt();
      var prefix = ee.String('s2_').cat(idx.format('%02d'));
      return ee.Feature(null, {
        site: cfg.name,
        scene_idx: idx,
        date_str: img.get('date_str'),
        system_index_first: img.get('system_index_first'),
        time_start_ms: ts,
        utc_iso: ee.Date(ts).format("yyyy-MM-dd'T'HH:mm:ss"),
        roi_clear_frac: img.get('roi_clear_frac'),
        solar_zenith: img.get('solar_zenith'),
        tile_count: img.get('tile_count'),
        batch_id: batchId,
        band_prefix: prefix,
        scale_factor_refl: 0.0001
      });
    })
  );

  Export.table.toDrive({
    collection: metaFeatures,
    description: cfg.name + '_S2_meta',
    folder: cfg.driveFolder,
    fileNamePrefix: cfg.name + '_S2_meta',
    fileFormat: 'CSV'
  });

  ee.Dictionary({
    candidate_count: dailyMosaics.size(),
    selected_count: selected.size()
  }).evaluate(function(info, err) {
    if (err || !info) {
      print('[' + cfg.name + '] S2 statistics failed:', err);
      return;
    }
    print('[' + cfg.name + '] S2 summary (clear>=' + S2_MIN_CLEAR_FRAC + '):', info);
    var actualCount = info.selected_count;
    if (!actualCount || actualCount <= 0) {
      return;
    }
    var nBatches = Math.ceil(actualCount / S2_BATCH_SIZE);
    for (var batchIdx = 0; batchIdx < nBatches; batchIdx++) {
      var startIdx = batchIdx * S2_BATCH_SIZE;
      var actualEnd = Math.min(startIdx + S2_BATCH_SIZE, actualCount);
      var batchImgs = ee.List.sequence(startIdx, actualEnd - 1).map(function(i) {
        var idx = ee.Number(i).toInt();
        var img = ee.Image(selList.get(idx)).select(S2_BANDS).unmask(0).toUint16();
        var prefix = ee.String('s2_').cat(idx.format('%02d')).cat('_');
        var newNames = ee.List(S2_BANDS).map(function(bn) {
          return prefix.cat(ee.String(bn));
        });
        return img.rename(newNames).set('system:index', idx.format('%02d'));
      });
      var batchStack = ee.ImageCollection.fromImages(batchImgs).toBands()
        .regexpRename('^[0-9]+_', '');

      Export.image.toDrive({
        image: batchStack.toUint16(),
        description: cfg.name + '_S2_batch' + batchIdx,
        folder: cfg.driveFolder,
        fileNamePrefix: cfg.name + '_S2_batch' + batchIdx,
        region: roi,
        scale: 10,
        crs: cfg.crs,
        maxPixels: 1e9,
        fileFormat: 'GeoTIFF',
        formatOptions: { cloudOptimized: true, noData: 0 }
      });
    }
  });
}

function processAndExportAux(cfg, roi) {

  var wc = ee.ImageCollection('ESA/WorldCover/v200').first()
    .select('Map').unmask(0).toInt16().rename('worldcover_2021');

  var murray = ee.ImageCollection('UQ/murray/Intertidal/v1_1/global_intertidal')
    .sort('system:time_start', false).first()
    .select('classification').unmask(0).toInt16().rename('murray_tidal_flat');

  var jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
    .select('occurrence').unmask(0).toInt16().rename('jrc_water_occ');

  var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic()
    .multiply(100).round().unmask(-32768).toInt16().rename('cop_dem_cm');

  var auxStack = wc.addBands([murray, jrc, dem]).toInt16();

  Export.image.toDrive({
    image: auxStack,
    description: cfg.name + '_Aux_10m',
    folder: cfg.driveFolder,
    fileNamePrefix: cfg.name + '_Aux_10m',
    region: roi,
    scale: 10,
    crs: cfg.crs,
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF',
    formatOptions: { cloudOptimized: true, noData: -32768 }
  });
}

var siteNames = (ACTIVE_SITE === 'ALL') ? Object.keys(SITES) : [ACTIVE_SITE];

siteNames.forEach(function(name) {
  var cfg = SITES[name];
  if (!cfg) {
    print('Unknown study site:', name);
    return;
  }
  var roi = makeRoi(cfg.bbox);
  Map.addLayer(roi, { color: 'FF3300' }, 'ROI_' + cfg.name);
  if (siteNames.length === 1) {
    Map.centerObject(roi, 11);
  }
  processAndExportS1(cfg, roi);
  processAndExportS2(cfg, roi);
  processAndExportAux(cfg, roi);
});
