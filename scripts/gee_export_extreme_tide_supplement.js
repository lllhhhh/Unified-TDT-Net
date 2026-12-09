// Google Earth Engine supplemental export script for extreme-tide Sentinel-2 scenes (2022-2023).

var ACTIVE_SITE = 'ALL';

var START_DATE = '2022-01-01';
var END_DATE   = '2024-01-01';

var MAX_LOW_SCENES  = 4;
var MAX_HIGH_SCENES = 4;

var MAX_TILE_CLOUD_PCT = 80;
var MIN_COASTAL_CLEAR6 = 0.80;
var MIN_ROI_CLEAR6     = 0.70;
var MAX_UPLAND_B2      = 0.068;
var MAX_WATER_B11      = 0.055;

var EXPORT_MAIPO_TILE_AUDIT = true;

var S2_BANDS = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12', 'SCL'];

var SITES = {
  gaoqiao_shankou: {
    name: 'gaoqiao_shankou',
    bbox: [109.68, 21.48, 109.81, 21.60],
    crs: 'EPSG:32649',
    driveFolder: 'TDT_gaoqiao_shankou',
    uplandDemMinM: 10,
    effLagH: 2.0,

    lowCandidates: [
      { date: '2022-05-22', h0: -1.473, hlag: -1.767 },
      { date: '2023-05-12', h0: -1.473, hlag: -1.735 },
      { date: '2022-07-16', h0: -1.189, hlag: -1.547 },
      { date: '2022-04-22', h0: -1.050, hlag: -1.399 },
      { date: '2023-06-11', h0: -1.062, hlag: -1.354 },
      { date: '2023-04-27', h0: -1.122, hlag: -1.344 },
      { date: '2022-02-26', h0: -1.320, hlag: -1.296 },
      { date: '2023-05-27', h0: -1.044, hlag: -1.248 },
      { date: '2022-06-06', h0: -0.991, hlag: -1.233 },
      { date: '2023-06-21', h0: -0.896, hlag: -1.202 },
      { date: '2022-06-21', h0: -0.870, hlag: -1.192 },
      { date: '2023-04-12', h0: -0.876, hlag: -1.191 },
      { date: '2023-02-16', h0: -1.260, hlag: -1.187 },
      { date: '2022-05-07', h0: -0.919, hlag: -1.177 },
      { date: '2022-06-16', h0: -0.712, hlag: -1.162 },
      { date: '2022-03-28', h0: -1.519, hlag: -1.146 },
      { date: '2023-03-18', h0: -1.580, hlag: -1.123 },
      { date: '2023-07-21', h0: -0.925, hlag: -1.077 },
      { date: '2023-03-03', h0: -1.152, hlag: -0.710 },
      { date: '2023-04-17', h0: -1.196, hlag: -0.655 },
      { date: '2022-01-02', h0: -1.326, hlag: -0.009 }
    ],

    highCandidates: [
      { date: '2022-11-28', h0: 1.763, hlag: 2.838 },
      { date: '2023-12-18', h0: 2.220, hlag: 2.632 },
      { date: '2022-01-07', h0: 1.984, hlag: 2.574 },
      { date: '2023-11-03', h0: 1.706, hlag: 2.391 },
      { date: '2023-12-03', h0: 1.805, hlag: 2.204 },
      { date: '2022-12-13', h0: 1.478, hlag: 2.147 },
      { date: '2022-11-13', h0: 1.170, hlag: 2.087 },
      { date: '2022-01-22', h0: 1.403, hlag: 2.032 },
      { date: '2023-10-04', h0: 1.229, hlag: 1.976 },
      { date: '2023-01-12', h0: 1.494, hlag: 1.890 },
      { date: '2023-10-19', h0: 0.854, hlag: 1.797 },
      { date: '2023-02-21', h0: 0.290, hlag: 1.749 },
      { date: '2022-10-04', h0: 2.236, hlag: 1.697 },
      { date: '2022-10-14', h0: 0.765, hlag: 1.663 },
      { date: '2023-01-27', h0: 1.516, hlag: 1.507 },
      { date: '2023-09-24', h0: 2.026, hlag: 1.440 },
      { date: '2022-11-03', h0: 1.818, hlag: 1.132 },
      { date: '2023-10-24', h0: 1.858, hlag: 1.128 },
      { date: '2023-09-09', h0: 1.697, hlag: 0.951 }
    ]
  },

  maipo_futian: {
    name: 'maipo_futian',
    bbox: [113.97, 22.46, 114.07, 22.55],
    crs: 'EPSG:32650',
    driveFolder: 'TDT_maipo_futian',
    uplandDemMinM: 10,
    effLagH: 2.5,

    existingDates: [
      '2022-01-04', '2022-01-19', '2022-03-10', '2022-03-15',
      '2022-04-04', '2022-04-14', '2022-05-04', '2022-07-23',
      '2022-09-06', '2022-10-11', '2022-10-21', '2022-11-20',
      '2022-12-25', '2022-12-30', '2023-01-19', '2023-01-29',
      '2023-02-23', '2023-02-28', '2023-03-05', '2023-09-21',
      '2023-10-31', '2023-11-15', '2023-11-25', '2023-12-25'
    ],

    lowCandidates: [
      { date: '2023-11-20', h0: -0.575, hlag: -1.131 },
      { date: '2022-11-30', h0: -0.467, hlag: -1.111 },
      { date: '2023-12-20', h0: -0.490, hlag: -1.045 },
      { date: '2022-10-31', h0: -0.285, hlag: -1.018 },
      { date: '2023-10-21', h0: -0.309, hlag: -0.997 },
      { date: '2023-12-05', h0: -0.417, hlag: -0.932 },
      { date: '2022-12-15', h0: -0.200, hlag: -0.924 },
      { date: '2023-11-05', h0: -0.442, hlag: -0.921 },
      { date: '2022-01-09', h0: -0.063, hlag: -0.875 },
      { date: '2023-10-06', h0: -0.302, hlag: -0.873 },
      { date: '2022-11-15', h0: -0.206, hlag: -0.867 },
      { date: '2023-01-14', h0:  0.001, hlag: -0.850 },
      { date: '2022-01-24', h0:  0.192, hlag: -0.779 },
      { date: '2022-10-16', h0: -0.054, hlag: -0.742 },
      { date: '2023-09-06', h0:  0.066, hlag: -0.666 },
      { date: '2022-10-01', h0:  0.199, hlag: -0.625 },
      { date: '2023-02-13', h0:  0.291, hlag: -0.610 },
      { date: '2022-02-08', h0:  0.273, hlag: -0.600 },
      { date: '2023-08-27', h0: -0.987, hlag: -0.218 },
      { date: '2022-10-06', h0: -0.980, hlag: -0.097 },
      { date: '2022-11-05', h0: -0.871, hlag:  0.000 },
      { date: '2023-09-26', h0: -0.965, hlag:  0.094 },
      { date: '2023-10-26', h0: -0.842, hlag:  0.233 }
    ],

    highCandidates: [
      { date: '2023-08-02', h0:  0.723, hlag: 1.634 },
      { date: '2022-08-12', h0:  0.497, hlag: 1.536 },
      { date: '2023-07-03', h0:  0.306, hlag: 1.455 },
      { date: '2023-09-01', h0:  0.863, hlag: 1.442 },
      { date: '2022-07-13', h0:  0.109, hlag: 1.380 },
      { date: '2023-07-18', h0:  0.523, hlag: 1.341 },
      { date: '2022-09-11', h0:  0.589, hlag: 1.326 },
      { date: '2023-06-18', h0:  0.297, hlag: 1.304 },
      { date: '2023-08-17', h0:  0.651, hlag: 1.303 },
      { date: '2022-08-27', h0:  0.368, hlag: 1.279 },
      { date: '2022-07-28', h0:  0.217, hlag: 1.216 },
      { date: '2022-05-19', h0:  1.483, hlag: 1.180 },
      { date: '2023-06-03', h0: -0.020, hlag: 1.159 },
      { date: '2023-05-19', h0:  0.094, hlag: 1.152 },
      { date: '2022-09-26', h0:  0.359, hlag: 1.118 },
      { date: '2022-06-03', h0:  1.275, hlag: 0.995 },
      { date: '2023-05-09', h0:  1.432, hlag: 0.989 },
      { date: '2022-06-18', h0:  1.548, hlag: 0.952 },
      { date: '2023-04-24', h0:  1.308, hlag: 0.861 },
      { date: '2022-07-03', h0:  1.335, hlag: 0.845 },
      { date: '2023-06-08', h0:  1.515, hlag: 0.805 },
      { date: '2023-05-24', h0:  1.314, hlag: 0.782 }
    ]
  },

  sundarbans_west: {
    name: 'sundarbans_west',
    bbox: [88.78, 22.08, 88.93, 22.22],
    crs: 'EPSG:32645',
    driveFolder: 'TDT_sundarbans_west',
    uplandDemMinM: 3,
    effLagH: 1.75,

    lowCandidates: [
      { date: '2023-01-29', h0: -0.367, hlag: -0.727 },
      { date: '2022-01-09', h0: -0.154, hlag: -0.710 },
      { date: '2022-11-30', h0: -0.257, hlag: -0.694 },
      { date: '2022-02-23', h0:  0.238, hlag: -0.617 },
      { date: '2023-11-20', h0: -0.247, hlag: -0.602 },
      { date: '2022-03-25', h0: -0.044, hlag: -0.582 },
      { date: '2023-03-15', h0: -0.062, hlag: -0.580 },
      { date: '2023-01-14', h0:  0.068, hlag: -0.576 },
      { date: '2022-02-08', h0: -0.006, hlag: -0.569 },
      { date: '2022-07-08', h0: -0.433, hlag: -0.560 },
      { date: '2022-01-24', h0:  0.328, hlag: -0.531 },
      { date: '2022-06-08', h0: -0.321, hlag: -0.487 },
      { date: '2023-12-05', h0: -0.268, hlag: -0.481 },
      { date: '2023-02-28', h0: -0.213, hlag: -0.446 },
      { date: '2022-12-15', h0:  0.046, hlag: -0.415 },
      { date: '2022-05-24', h0: -0.599, hlag: -0.390 },
      { date: '2023-05-14', h0: -0.668, hlag: -0.366 },
      { date: '2022-11-20', h0: -0.666, hlag:  0.116 },
      { date: '2023-01-19', h0: -0.648, hlag:  0.152 }
    ],

    highCandidates: [
      { date: '2023-09-01', h0: 1.708, hlag: 1.784 },
      { date: '2022-09-11', h0: 1.470, hlag: 1.730 },
      { date: '2022-08-12', h0: 1.287, hlag: 1.720 },
      { date: '2023-08-02', h0: 1.396, hlag: 1.701 },
      { date: '2023-04-19', h0: 0.731, hlag: 1.587 },
      { date: '2023-10-01', h0: 1.567, hlag: 1.540 },
      { date: '2022-09-26', h0: 1.059, hlag: 1.533 },
      { date: '2022-07-13', h0: 0.779, hlag: 1.526 },
      { date: '2023-05-19', h0: 0.855, hlag: 1.519 },
      { date: '2022-10-26', h0: 0.997, hlag: 1.514 },
      { date: '2022-10-11', h0: 1.260, hlag: 1.467 },
      { date: '2022-03-20', h0: 1.633, hlag: 1.293 },
      { date: '2022-04-19', h0: 1.716, hlag: 1.224 },
      { date: '2023-04-09', h0: 1.527, hlag: 0.987 },
      { date: '2023-03-10', h0: 1.441, hlag: 0.955 },
      { date: '2022-03-05', h0: 1.495, hlag: 0.916 },
      { date: '2023-02-23', h0: 1.536, hlag: 0.664 }
    ]
  }
};

function makeRoi(bbox) {
  return ee.Geometry.BBox(bbox[0], bbox[1], bbox[2], bbox[3]);
}

function joinEeStrings(eeList, sep) {
  var list = ee.List(eeList);
  return ee.String(
    ee.Algorithms.If(
      list.size().eq(0),
      '',
      list.slice(1).iterate(function(item, acc) {
        return ee.String(acc).cat(sep).cat(ee.String(item));
      }, ee.String(list.get(0)))
    )
  );
}

function buildAuxMasks(cfg) {
  var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').unmask(0);
  var murray = ee.ImageCollection('UQ/murray/Intertidal/v1_1/global_intertidal')
    .sort('system:time_start', false).first().select('classification').unmask(0);
  var jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0);
  var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().unmask(-999);

  var coastalMask = wc.eq(80).or(wc.eq(90)).or(wc.eq(95))
    .or(murray.eq(1))
    .or(dem.gte(-2).and(dem.lte(8)));
  var uplandTreeMask = wc.eq(10).and(dem.gte(cfg.uplandDemMinM));
  var deepWaterMask = wc.eq(80).and(jrc.gte(95));

  return {
    coastal: coastalMask,
    uplandTree: uplandTreeMask,
    deepWater: deepWaterMask
  };
}

function reduceScalar(img, bandName, reducer, roi, crs, scale, fallback) {
  var stats = img.select(bandName).reduceRegion({
    reducer: reducer,
    geometry: roi,
    crs: crs,
    scale: scale,
    maxPixels: 1e7,
    tileScale: 4,
    bestEffort: true
  });

  var rawVal = stats.get(bandName, fallback);
  return ee.Number(ee.Algorithms.If(ee.Algorithms.IsEqual(rawVal, null), fallback, rawVal));
}

function buildAll6Mask(img) {
  return img.select('SCL').mask()
    .and(img.select('B2').mask()).and(img.select('B2').gt(0))
    .and(img.select('B3').mask()).and(img.select('B3').gt(0))
    .and(img.select('B4').mask()).and(img.select('B4').gt(0))
    .and(img.select('B8').mask()).and(img.select('B8').gt(0))
    .and(img.select('B11').mask()).and(img.select('B11').gt(0))
    .and(img.select('B12').mask()).and(img.select('B12').gt(0));
}

function buildClear6Mask(mosaic) {
  var scl = mosaic.select('SCL');
  var sclOk = scl.eq(4).or(scl.eq(5)).or(scl.eq(6)).or(scl.eq(7));
  return sclOk.and(buildAll6Mask(mosaic));
}

function processSupplementS2(cfg, roi) {
  var candDateList = [];
  var roleDictObj = {};
  var rankDictObj = {};
  var h0DictObj = {};
  var hlagDictObj = {};

  cfg.lowCandidates.forEach(function(item, i) {
    if (roleDictObj[item.date]) return;
    candDateList.push(item.date);
    roleDictObj[item.date] = 'low';
    rankDictObj[item.date] = i;
    h0DictObj[item.date] = item.h0;
    hlagDictObj[item.date] = item.hlag;
  });
  cfg.highCandidates.forEach(function(item, i) {
    if (roleDictObj[item.date]) return;
    candDateList.push(item.date);
    roleDictObj[item.date] = 'high';
    rankDictObj[item.date] = i;
    h0DictObj[item.date] = item.h0;
    hlagDictObj[item.date] = item.hlag;
  });

  var eeCandDates = ee.List(candDateList);
  var eeRoleDict  = ee.Dictionary(roleDictObj);
  var eeRankDict  = ee.Dictionary(rankDictObj);
  var eeH0Dict    = ee.Dictionary(h0DictObj);
  var eeHlagDict  = ee.Dictionary(hlagDictObj);

  var masks = buildAuxMasks(cfg);

  var rawS2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate(START_DATE, END_DATE)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', MAX_TILE_CLOUD_PCT))
    .map(function(img) {
      return img.set('date_str', ee.Date(img.get('system:time_start')).format('yyyy-MM-dd'));
    })
    .filter(ee.Filter.inList('date_str', eeCandDates));

  var distinctDays = rawS2.distinct(['date_str']);
  var joinedDays = ee.ImageCollection(
    ee.Join.saveAll('day_matches').apply(
      distinctDays,
      rawS2,
      ee.Filter.equals({ leftField: 'date_str', rightField: 'date_str' })
    )
  );

  var evaluatedDays = joinedDays.map(function(repImg) {
    var dStr = ee.String(repImg.get('date_str'));
    var rawDayCol = ee.ImageCollection.fromImages(ee.List(repImg.get('day_matches')));

    var sortedTiles = rawDayCol
      .map(function(tile) {
        var tileKey = ee.String(tile.get('MGRS_TILE')).cat('_').cat(ee.String(tile.get('system:index')));
        return tile.set('sort_key', tileKey);
      })
      .sort('sort_key', true);
    var tileList = sortedTiles.toList(sortedTiles.size());
    var scoredCol = ee.ImageCollection.fromImages(
      ee.List.sequence(0, sortedTiles.size().subtract(1)).map(function(i) {
        var idx = ee.Number(i).toInt();
        var tile = ee.Image(tileList.get(idx));
        var tileAll6 = buildAll6Mask(tile);
        var tileClear6 = buildClear6Mask(tile);

        var qBand = tileClear6.toInt32().multiply(1000).add(idx.add(1)).toInt32().rename('q_score');
        return tile.select(S2_BANDS).toUint16().addBands(qBand).updateMask(tileAll6);
      })
    );
    var mosaic = scoredCol.qualityMosaic('q_score').select(S2_BANDS);

    var clear6 = buildClear6Mask(mosaic);

    var clear6Unmasked = clear6.unmask(0, false).rename('c');
    var roiClear6 = reduceScalar(
      clear6Unmasked, 'c', ee.Reducer.mean(), roi, cfg.crs, 100, 0
    );
    var coastalClear6 = reduceScalar(
      clear6Unmasked.updateMask(masks.coastal), 'c', ee.Reducer.mean(), roi, cfg.crs, 100, 0
    );

    var uplandB2 = reduceScalar(
      mosaic.select('B2').multiply(0.0001).updateMask(masks.uplandTree.and(clear6)).rename('b2'),
      'b2', ee.Reducer.median(), roi, cfg.crs, 100, -1
    );
    var waterB11 = reduceScalar(
      mosaic.select('B11').multiply(0.0001).updateMask(masks.deepWater.and(clear6)).rename('b11'),
      'b11', ee.Reducer.median(), roi, cfg.crs, 100, -1
    );

    var tMin = ee.Number(rawDayCol.aggregate_min('system:time_start'));
    var tMax = ee.Number(rawDayCol.aggregate_max('system:time_start'));
    var tSpan = tMax.subtract(tMin);
    var tileIds = joinEeStrings(rawDayCol.aggregate_array('system:index'), '|');
    var mgrsTiles = joinEeStrings(ee.List(rawDayCol.aggregate_array('MGRS_TILE')).distinct().sort(), '|');
    var firstImg = ee.Image(rawDayCol.sort('system:time_start').first());

    var uplandB2Ok = uplandB2.lt(0).or(uplandB2.lte(MAX_UPLAND_B2));
    var waterB11Ok = waterB11.lt(0).or(waterB11.lte(MAX_WATER_B11));
    var passed = coastalClear6.gte(MIN_COASTAL_CLEAR6)
      .and(roiClear6.gte(MIN_ROI_CLEAR6))
      .and(uplandB2Ok)
      .and(waterB11Ok);

    return mosaic.set({
      'date_str': dStr,
      'tide_role': eeRoleDict.get(dStr),
      'priority_rank': ee.Number(eeRankDict.get(dStr)),
      'fes_h0_m': ee.Number(eeH0Dict.get(dStr)),
      'fes_hlag_m': ee.Number(eeHlagDict.get(dStr)),
      'system:time_start': tMin,
      'time_start_ms': tMin,
      'time_end_ms': tMax,
      'time_span_ms': tSpan,
      'utc_iso': ee.Date(tMin).format("yyyy-MM-dd'T'HH:mm:ss"),
      'system_index_first': firstImg.get('system:index'),
      'tile_ids': tileIds,
      'mgrs_tiles': mgrsTiles,
      'tile_count': rawDayCol.size(),
      'solar_zenith': ee.Number(rawDayCol.aggregate_mean('MEAN_SOLAR_ZENITH_ANGLE')),
      'roi_clear6_frac': roiClear6,
      'coastal_clear6_frac': coastalClear6,
      'upland_b2_med': uplandB2,
      'water_b11_med': waterB11,
      'qc_passed': passed
    });
  });

  var summaryFc = evaluatedDays.map(function(img) {
    return ee.Feature(null, img.toDictionary([
      'date_str', 'tide_role', 'priority_rank', 'fes_h0_m', 'fes_hlag_m',
      'roi_clear6_frac', 'coastal_clear6_frac', 'upland_b2_med', 'water_b11_med',
      'tile_count', 'mgrs_tiles', 'time_span_ms', 'qc_passed'
    ]));
  });

  summaryFc.evaluate(function(fcObj, err) {
    if (err || !fcObj || !fcObj.features) {
      print('[' + cfg.name + '] Candidate date evaluation failed:', err);
      return;
    }
    var rows = fcObj.features.map(function(f) { return f.properties; });
    var passedLow = rows.filter(function(r) { return r.qc_passed && r.tide_role === 'low'; })
      .sort(function(a, b) { return a.priority_rank - b.priority_rank; });
    var passedHigh = rows.filter(function(r) { return r.qc_passed && r.tide_role === 'high'; })
      .sort(function(a, b) { return a.priority_rank - b.priority_rank; });
    var rejectedLow = rows.filter(function(r) { return !r.qc_passed && r.tide_role === 'low'; })
      .sort(function(a, b) { return b.coastal_clear6_frac - a.coastal_clear6_frac; });

    var pickedLow = passedLow.slice(0, MAX_LOW_SCENES);
    var pickedHigh = passedHigh.slice(0, MAX_HIGH_SCENES);
    var picked = pickedLow.concat(pickedHigh).sort(function(a, b) {
      return a.date_str < b.date_str ? -1 : (a.date_str > b.date_str ? 1 : 0);
    });

    print('================================================================');
    print('[' + cfg.name + '] Extreme-tide supplement summary (evaluated=' + rows.length +
      ', passed_low=' + passedLow.length + ', passed_high=' + passedHigh.length +
      ', selected=' + picked.length + '):');
    print('  Selected supplemental scenes:', picked);
    if (pickedLow.length < MAX_LOW_SCENES && rejectedLow.length > 0) {
      print('  [Note] Top 6 clearest rejected low-tide candidates:', rejectedLow.slice(0, 6));
    }

    if (picked.length === 0) {
      print('[' + cfg.name + '] No supplemental scenes passed QC; no export task created.');
      return;
    }

    var pickedDates = picked.map(function(r) { return r.date_str; });
    var selCol = evaluatedDays
      .filter(ee.Filter.inList('date_str', ee.List(pickedDates)))
      .sort('system:time_start');
    var selList = selCol.toList(picked.length);

    var stackList = ee.List.sequence(0, picked.length - 1).map(function(i) {
      var idx = ee.Number(i).toInt();
      var img = ee.Image(selList.get(idx)).select(S2_BANDS).unmask(0).toUint16();
      var prefix = ee.String('s2s_').cat(idx.format('%02d')).cat('_');
      var newNames = ee.List(S2_BANDS).map(function(bn) {
        return prefix.cat(ee.String(bn));
      });
      return img.rename(newNames).set('system:index', idx.format('%02d'));
    });

    var suppStack = ee.ImageCollection.fromImages(stackList).toBands()
      .regexpRename('^[0-9]+_', '');

    var metaFeatures = ee.FeatureCollection(
      ee.List.sequence(0, picked.length - 1).map(function(i) {
        var idx = ee.Number(i).toInt();
        var img = ee.Image(selList.get(idx));
        var prefix = ee.String('s2s_').cat(idx.format('%02d'));
        return ee.Feature(null, {
          site: cfg.name,
          scene_idx: idx,
          date_str: img.get('date_str'),
          tide_role: img.get('tide_role'),
          fes_h0_m: img.get('fes_h0_m'),
          fes_hlag_m: img.get('fes_hlag_m'),
          system_index_first: img.get('system_index_first'),
          tile_ids: img.get('tile_ids'),
          mgrs_tiles: img.get('mgrs_tiles'),
          tile_count: img.get('tile_count'),
          time_start_ms: img.get('time_start_ms'),
          time_end_ms: img.get('time_end_ms'),
          time_span_ms: img.get('time_span_ms'),
          utc_iso: img.get('utc_iso'),
          roi_clear_frac: img.get('roi_clear6_frac'),
          coastal_clear6_frac: img.get('coastal_clear6_frac'),
          upland_b2_med: img.get('upland_b2_med'),
          water_b11_med: img.get('water_b11_med'),
          solar_zenith: img.get('solar_zenith'),
          batch_id: 'supp',
          band_prefix: prefix,
          scale_factor_refl: 0.0001
        });
      })
    );

    Export.image.toDrive({
      image: suppStack.toUint16(),
      description: cfg.name + '_S2_supp',
      folder: cfg.driveFolder,
      fileNamePrefix: cfg.name + '_S2_supp',
      region: roi,
      scale: 10,
      crs: cfg.crs,
      maxPixels: 1e9,
      fileFormat: 'GeoTIFF',
      formatOptions: { cloudOptimized: true, noData: 0 }
    });

    Export.table.toDrive({
      collection: metaFeatures,
      description: cfg.name + '_S2_supp_meta',
      folder: cfg.driveFolder,
      fileNamePrefix: cfg.name + '_S2_supp_meta',
      fileFormat: 'CSV'
    });
  });
}

function exportMaipoExistingTileAudit(cfg, roi) {
  if (!cfg.existingDates || cfg.existingDates.length === 0) return;
  var roiArea = roi.area(100);
  var rawExisting = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filterDate(START_DATE, END_DATE)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 65))
    .map(function(img) {
      return img.set('date_str', ee.Date(img.get('system:time_start')).format('yyyy-MM-dd'));
    })
    .filter(ee.Filter.inList('date_str', ee.List(cfg.existingDates)))
    .sort('system:time_start');

  var auditFc = rawExisting.map(function(img) {
    var ts = ee.Number(img.get('system:time_start'));
    var geomCov = img.geometry().intersection(roi, 100).area(100).divide(roiArea);
    var all6 = buildAll6Mask(img);

    var valid6Cov = reduceScalar(
      all6.unmask(0, false).rename('v'), 'v', ee.Reducer.mean(), roi, cfg.crs, 100, 0
    );
    return ee.Feature(null, {
      site: cfg.name,
      date_str: img.get('date_str'),
      system_index: img.get('system:index'),
      mgrs_tile: img.get('MGRS_TILE'),
      datatake_id: img.get('DATATAKE_IDENTIFIER'),
      spacecraft: img.get('SPACECRAFT_NAME'),
      sensing_orbit_num: img.get('SENSING_ORBIT_NUMBER'),
      time_start_ms: ts,
      utc_iso: ee.Date(ts).format("yyyy-MM-dd'T'HH:mm:ss"),
      solar_zenith: img.get('MEAN_SOLAR_ZENITH_ANGLE'),
      solar_azimuth: img.get('MEAN_SOLAR_AZIMUTH_ANGLE'),
      cloudy_pixel_pct: img.get('CLOUDY_PIXEL_PERCENTAGE'),
      tile_geom_cov_frac: geomCov,
      tile_valid6_cov_frac: valid6Cov
    });
  });

  print('[maipo_futian] Existing 24-scene tile provenance count:', auditFc.size());
  Export.table.toDrive({
    collection: auditFc,
    description: cfg.name + '_S2_existing_tile_audit',
    folder: cfg.driveFolder,
    fileNamePrefix: cfg.name + '_S2_existing_tile_audit',
    fileFormat: 'CSV'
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
  Map.addLayer(roi, { color: '00CCFF' }, 'ROI_supp_' + cfg.name);
  processSupplementS2(cfg, roi);
  if (EXPORT_MAIPO_TILE_AUDIT && name === 'maipo_futian') {
    exportMaipoExistingTileAudit(cfg, roi);
  }
});
