// Longitude and latitude to Web Mercator metres for the hosts that do not go through
// datashader-wasm (WebGPU, the JS CPU loop, the deck.gl layer). Same formula and operation
// order as datashader-core's projection module and datashader.utils.lnglat_to_meters, in
// float64; the geo parity fixtures hold both to datashader.
const EARTH_RADIUS = 6378137;
const HALF_WORLD = Math.PI * EARTH_RADIUS;
/** Latitude in degrees of the north edge of the Web Mercator square. */
export const MAX_LATITUDE = 85.0511287798066;

/** Web Mercator easting in metres of a longitude in degrees. */
export const easting = (lng) => (lng * HALF_WORLD) / 180;

/**
 * Web Mercator northing in metres of a latitude in degrees. Not clamped, like datashader:
 * beyond {@link MAX_LATITUDE} points land outside the square (-90 at -Infinity).
 */
export const northing = (lat) => (Math.log(Math.tan(((90 + lat) * Math.PI) / 360)) * HALF_WORLD) / Math.PI;

/** Web Mercator metres of a longitude and latitude in degrees. @returns {[number, number]} */
export function lngLatToMeters(lng, lat) {
  return [easting(lng), northing(lat)];
}

/** Longitude and latitude of Web Mercator metres. @returns {[number, number]} */
export function metersToLngLat(x, y) {
  return [(x / HALF_WORLD) * 180, ((2 * Math.atan(Math.exp(y / EARTH_RADIUS)) - Math.PI / 2) * 180) / Math.PI];
}

/**
 * Projects longitude and latitude columns to float64 Web Mercator metres.
 * @param {ArrayLike<number>} lng
 * @param {ArrayLike<number>} lat
 * @returns {{x: Float64Array, y: Float64Array}}
 */
export function projectLngLat(lng, lat) {
  if (lng.length !== lat.length) throw new Error('longitude and latitude must have the same length');
  const x = new Float64Array(lng.length);
  const y = new Float64Array(lng.length);
  for (let i = 0; i < lng.length; i++) {
    x[i] = easting(lng[i]);
    y[i] = northing(lat[i]);
  }
  return { x, y };
}

/**
 * Ranges in metres of ranges given in `coordinates`: 'lnglat' degrees, with latitudes clamped
 * to the Web Mercator square, or 'mercator' and 'cartesian' as they are.
 * @param {'lnglat' | 'mercator' | 'cartesian'} coordinates
 * @param {[number, number]} xRange
 * @param {[number, number]} yRange
 * @returns {[[number, number], [number, number]]}
 */
export function projectRanges(coordinates, xRange, yRange) {
  if (coordinates === 'mercator' || coordinates === 'cartesian') return [xRange, yRange];
  if (coordinates !== 'lnglat') {
    throw new Error(`coordinates must be 'cartesian', 'mercator' or 'lnglat', got '${coordinates}'`);
  }
  const lat = (v) => northing(Math.min(Math.max(v, -MAX_LATITUDE), MAX_LATITUDE));
  return [
    [easting(xRange[0]), easting(xRange[1])],
    [lat(yRange[0]), lat(yRange[1])],
  ];
}
